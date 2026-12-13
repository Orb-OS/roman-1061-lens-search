"""CNN model, training and scoring core: a verbatim excerpt for reading, not a standalone script.

Source: the Apple M2 Max Mac job runner mac/roman_cnn_train_job.sh (sha256 805ec3300169957da11f74958ff0c75dc1ef8c47dd8239151af103e854694da5), which is withheld from this public
copy because it interleaves this code with host-specific sandbox and network guards. Copied verbatim:
  runner lines 469 to 484 and 511 to 523 (training settings),
  runner lines 1255 to 1657 and 1824 to 2105 (the body of the TRAIN_CORE string: model, data, batches,
  learning-rate schedule, metrics, prediction with 8-view test-time augmentation, and the training/scoring loop).
Omitted: runner lines 485 to 510 and 1658 to 1823 (process, compiler and module guards), and everything else in
the runner (input pinning, environment isolation, the job wrapper). Calls from run_train into omitted guard
functions are left as written. Renderer: mac/cnn_render.py; simulation set builder: mac/cnn_simset.py.
"""

# ---- training settings (runner lines 469 to 484) ----
# Training settings (all pinned here; the plan cannot change them).
SEED_TRAIN = 20261213
STAMP = 128                          # px, 7.04" at 0.0549835"/px
IN_CHANNELS = 10                     # raw f062..f213, then the same bands after the v1 host model is subtracted
NUM_CLASSES = 3                      # 0 normal host, 1 arc-like contaminant (rejected v1 flag), 2 lens
WIDTHS = ((64, 1), (128, 2), (256, 2), (512, 2))  # ResNet-18 style: two basic blocks per stage (as the smoke job)
BATCH = 32                           # the measured smoke-run minibatch (109 stamps/s at 128 px, 5 bands)
EVAL_BATCH = 128
PRETRAIN_EPOCHS = 80                 # 80 x 40,960 stamps at about 105 stamps/s is about 8.7 h of training
PRETRAIN_LR = 0.02
WARMUP_EPOCHS = 1
FINETUNE_EPOCHS = 20
FT_SIM_SHARDS = 8                    # the fine-tune simulation pool: the first 8 train shards (8,192 stamps)
# Review 1 S3 (12 Dec): hard negatives from the validation cells are left out (set_rows), so the validation cells stay
# unseen in fine-tuning; the pinned data are unchanged (20 of the 404 staged hard negatives).
HARDNEG_EXCLUDE_CELLS = ('054m53x61y55', '054m53x62y63')

# ---- training settings (runner lines 511 to 523) ----
FINETUNE_LR = 0.002
HARDNEG_REPEAT = 8                   # each hard negative appears 8 times per fine-tune epoch, each with a random dihedral view
MOMENTUM = 0.9
WEIGHT_DECAY = 1e-4
TTA = 8                              # final evaluation and scoring: mean of the 8 dihedral views
FPR_POINTS = (1e-2, 1e-3)
THETA_BINS = (0.0, 0.6, 0.8, 1.2, 9.9)  # research addition N8: recall in bins <0.6, 0.6-0.8, 0.8-1.2, >1.2"
CAL_BINS = 10
ECL_EXCLUDE_AS = 5.0                 # field hosts this close to an ECLIPSE lens are left out of its rank
MODEL_SPEC = dict(arch='resnet18-style', in_channels=IN_CHANNELS, classes=NUM_CLASSES, widths=[list(w) for w in WIDTHS],
                  stamp=STAMP)
# Lead (11 Dec, review checklist): the BLAS and OpenMP thread environment is set for every child process.
CPU_THREADS = 8

# ---- TRAIN_CORE body (runner lines 1255 to 1657) ----
import hashlib
import math
import numpy as np

R = {}

class CapReached(Exception):
    pass

def build_model(torch):
    nn = torch.nn
    class Block(nn.Module):
        def __init__(self, cin, cout, stride):
            super().__init__()
            self.c1 = nn.Conv2d(cin, cout, 3, stride, 1, bias=False)
            self.b1 = nn.BatchNorm2d(cout)
            self.c2 = nn.Conv2d(cout, cout, 3, 1, 1, bias=False)
            self.b2 = nn.BatchNorm2d(cout)
            self.down = None
            if stride != 1 or cin != cout:
                self.down = nn.Sequential(nn.Conv2d(cin, cout, 1, stride, bias=False), nn.BatchNorm2d(cout))
        def forward(self, x):
            y = torch.relu(self.b1(self.c1(x)))
            y = self.b2(self.c2(y))
            return torch.relu(y + (x if self.down is None else self.down(x)))
    class LensResNet18(nn.Module):
        def __init__(self):
            super().__init__()
            self.stem = nn.Sequential(nn.Conv2d(IN_CHANNELS, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU())
            layers, cin = [], 64
            for cout, stride in WIDTHS:
                layers += [Block(cin, cout, stride), Block(cout, cout, 1)]
                cin = cout
            self.layers = nn.Sequential(*layers)
            self.head = nn.Linear(cin, NUM_CLASSES)
        def forward(self, x):
            x = self.layers(self.stem(x))
            return self.head(torch.flatten(torch.nn.functional.adaptive_avg_pool2d(x, 1), 1))
    return LensResNet18()

# ---- numpy-only helpers (also run on the Windows laptop by the tests) ----
def npy_dtype(a):
    return a.dtype.str

def tensor_manifest(arrays):
    """{name: [shape, npy dtype, sha256 of the C-order data bytes]} - the bytes np.save writes after the header."""
    return {k: [list(a.shape), npy_dtype(a), hashlib.sha256(np.asarray(a, order='C').tobytes()).hexdigest()]
            for k, a in sorted(arrays.items())}

def check_arrays(arrays, expected):
    """Exact names, shapes and dtypes against EXPECTED_STATE or EXPECTED_MOMENTUM; plain arrays only."""
    if set(arrays) != set(expected):
        raise ValueError('Checkpoint names differ: extra %r missing %r' % (sorted(set(arrays) - set(expected))[:5],
                                                                          sorted(set(expected) - set(arrays))[:5]))
    for k, (shape, dtype) in expected.items():
        a = arrays[k]
        if a.dtype.hasobject or list(a.shape) != list(shape) or npy_dtype(a) != dtype:
            raise ValueError('Checkpoint array %s: %s %s, expected %s %s' % (k, a.shape, a.dtype, shape, dtype))
        if a.dtype.kind == 'f' and not np.isfinite(a).all():
            raise ValueError('Non-finite values in checkpoint array '+k)

def load_npz(path, expected):
    z = np.load(path, allow_pickle=False)
    arrays = {k: z[k] for k in z.files}
    check_arrays(arrays, expected)
    return arrays

def save_npz(path, arrays):
    """Plain arrays to an uncompressed NPZ, written to a partial name and renamed into place; returns its manifest."""
    tmp = path + '.partial'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'wb') as stream:
        np.savez(stream, **{k: np.asarray(a, order='C') for k, a in arrays.items()})
    os.replace(tmp, path)
    with open(path, 'rb') as stream:
        sha = hashlib.file_digest(stream, 'sha256').hexdigest()
    return dict(sha256=sha, bytes=os.path.getsize(path), tensors=tensor_manifest(arrays))

def write_json(path, body):
    tmp = path + '.partial'
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'w', encoding='utf8') as stream:
        json.dump(body, stream, default=str)
    os.replace(tmp, path)

# ---- the stamp sets, rendered in this stage from the pinned inputs (Ops, 11 Dec) ----
SET_KEYS = ('x', 'y', 'id', 'cell', 'label', 'theta_e', 'mag', 'n_src', 'prior', 'uid', 'ra', 'dec')
HOST_KEYS = ('fx', 'fy', 'cell', 'label', 'ra', 'dec')
POP_KEYS = ('id', 'hid', 'split', 'y', 'shard', 'slot', 'dx', 'dy', 'psf', 'par', 'clumps', 'prior')
REAL_KEYS = ('raw', 'cx', 'cy', 'y', 'set', 'cell', 'label', 'uid', 'ra', 'dec', 'id')
REF_KEYS = ('source', 'index', 'x', 'sha256')

def npz_arrays(path, keys):
    z = np.load(str(path), allow_pickle=False)
    if set(z.files) != set(keys):
        raise ValueError('Unexpected arrays in ' + os.path.basename(str(path)))
    out = {k: z[k] for k in keys}
    if any(a.dtype.hasobject for a in out.values()):
        raise ValueError('Object array in ' + os.path.basename(str(path)))
    return out

def load_inputs(data, files):
    """The pinned inputs by kind (names from the driver's table). The host cutouts are one float16 .npy, memory-mapped
    read-only (the render threads share the one mapping); everything else is a small NPZ of plain arrays."""
    H = npz_arrays(data / files['hostmeta'][0], HOST_KEYS)
    H['raw'] = np.load(str(data / files['hosts'][0]), mmap_mode='r', allow_pickle=False)
    pop = npz_arrays(data / files['population'][0], POP_KEYS)
    psf = npz_arrays(data / files['psfs'][0], ('psf', 'cells'))['psf']
    real = npz_arrays(data / files['real'][0], REAL_KEYS)
    ref = npz_arrays(data / files['reference'][0], REF_KEYS)
    n = len(H['raw'])
    if (n != len(H['fx']) or H['raw'].dtype != np.float16 or H['raw'].shape[1:] != (5, STAMP + 10, STAMP + 10)
            or real['raw'].dtype != np.float16 or len(pop['hid']) == 0 or pop['hid'].min() < 0
            or pop['hid'].max() >= n or pop['psf'].max() >= len(psf)
            or set(np.unique(pop['y']).tolist()) - {-1, 0, 2}):
        raise ValueError('Pinned inputs are not as expected')
    return dict(H=H, pop=pop, psf=psf, real=real, ref=ref)

def render_one(RENDER, inputs, kind, i):
    """One stamp, (10, 128, 128) float32, by the pinned renderer; the Windows laptop builder calls the same two functions."""
    if kind == 'real':
        r = inputs['real']
        return RENDER.real_stamp(r['raw'][i], r['cx'][i], r['cy'][i])
    H, pop, psf = inputs['H'], inputs['pop'], inputs['psf']
    h = int(pop['hid'][i])
    return RENDER.sim_stamp(H['raw'][h], H['fx'][h], H['fy'][h], pop['dx'][i], pop['dy'][i], pop['y'][i] == 2,
                            pop['par'][i], pop['clumps'][i], psf[pop['psf'][i]] if pop['psf'][i] >= 0 else None)

def reference_check(RENDER, inputs):
    """Re-render the reference stamps and compare them with the Windows laptop renders of the same bytes (cross-platform drift)."""
    ref = inputs['ref']
    x = np.stack([render_one(RENDER, inputs, str(k), int(i)) for k, i in zip(ref['source'], ref['index'])])
    scale = np.array(list(NORM_SCALE) * 2, np.float64).reshape(1, IN_CHANNELS, 1, 1)
    diff = np.abs(x.astype(np.float64) - ref['x'].astype(np.float64))
    bad = diff > REF_ABS_TOL * scale + REF_REL_TOL * np.abs(ref['x'].astype(np.float64))
    out = dict(n=int(len(x)), exact=int(sum(RENDER.x_sha256(a) == str(s) for a, s in zip(x, ref['sha256']))),
               bad_fraction=float(bad.mean()), max_abs_over_scale=float((diff / scale).max()))
    R['reference'] = out
    if out['bad_fraction'] > REF_MAX_BAD:
        raise RuntimeError('Reference stamps differ from the Windows laptop renders (bad fraction %.2e)' % out['bad_fraction'])
    return out

def set_rows(inputs):
    """{set name: (kind, row indices)}: train-NNN, val-NNN and field-NNN from the population (rows in slot order);
    hardneg and eclipse from the real cutouts. Hard negatives in HARDNEG_EXCLUDE_CELLS (the validation cells) are left
    out (review 1 S3)."""
    pop, real = inputs['pop'], inputs['real']
    sets = {}
    for split, prefix in ((0, 'train'), (1, 'val'), (2, 'field')):
        m = pop['split'] == split
        for sh in np.unique(pop['shard'][m]):
            idx = np.flatnonzero(m & (pop['shard'] == sh))
            sets['%s-%03d' % (prefix, int(sh))] = ('pop', idx[np.argsort(pop['slot'][idx], kind='stable')])
    for code, name in ((1, 'hardneg'), (3, 'eclipse')):
        idx = np.flatnonzero(real['set'] == code)
        if code == 1:
            idx = idx[~np.isin(real['cell'][idx], HARDNEG_EXCLUDE_CELLS)]
        if len(idx):
            sets[name] = ('real', idx)
    return sets

def smoke_sets(sets, SM):
    """Smoke mode: the first SM['rows'][kind] rows of the first set of each kind (train-000, val-000, field-000,
    hardneg, eclipse); nothing else is rendered."""
    out = {}
    for prefix, n in SM['rows'].items():
        names = sorted(k for k in sets if k == prefix or k.startswith(prefix + '-'))
        if names:
            kind, idx = sets[names[0]]
            out[names[0]] = (kind, idx[:n])
    return out

def smoke_need(phase, sets, SM):
    """Smoke mode: (the smoke sets, the sets this sub-stage renders): phase_sets of the smoke sets, and for the score
    step the validation subset as well."""
    sets = smoke_sets(sets, SM)
    need = phase_sets(phase, sets)
    if phase == 'score':
        need = [n for n in sorted(sets) if n.startswith('val-')] + need
    return sets, need

def phase_sets(phase, sets):
    """pretrain: train and val; finetune: the first FT_SIM_SHARDS train sets, val, hardneg, eclipse; score: field and
    eclipse (the ECLIPSE leave-one-out ranks against the field come from the score phase)."""
    names = sorted(sets)
    pick = lambda p: [n for n in names if n.startswith(p)]  # noqa: E731
    if phase == 'pretrain':
        return pick('train-') + pick('val-')
    if phase == 'finetune':
        return pick('train-')[:FT_SIM_SHARDS] + pick('val-') + pick('hardneg') + pick('eclipse')
    return pick('field-') + pick('eclipse')

def set_meta(RENDER, inputs, kind, idx):
    if kind == 'real':
        r = inputs['real']
        nan = np.full(len(idx), np.nan, np.float32)
        return dict(y=r['y'][idx], id=r['id'][idx], cell=r['cell'][idx], label=r['label'][idx], theta_e=nan, mag=nan,
                    n_src=nan, prior=nan, uid=r['uid'][idx], ra=r['ra'][idx], dec=r['dec'][idx])
    H, pop = inputs['H'], inputs['pop']
    h = pop['hid'][idx]
    par = pop['par'][idx]
    col = lambda k: par[:, RENDER.PAR.index(k)].astype(np.float32)  # noqa: E731
    return dict(y=pop['y'][idx], id=pop['id'][idx], cell=H['cell'][h], label=H['label'][h], theta_e=col('theta_e'),
                mag=col('mag_f146'), n_src=col('n_src'), prior=pop['prior'][idx], uid=np.full(len(idx), '', '<U16'),
                ra=H['ra'][h], dec=H['dec'][h])

def render_set(RENDER, inputs, kind, idx, path, until, threads=None):
    """Render one set into a float16 .npy in the job's own cache (written once, np.lib.format), with RENDER_THREADS
    threads; every stamp is a pure function of the pinned inputs. Returns the sha256 of the set's C-order bytes."""
    import concurrent.futures
    x = np.lib.format.open_memmap(str(path), mode='w+', dtype=np.float16, shape=(len(idx), IN_CHANNELS, STAMP, STAMP))

    def one(j):
        if time.monotonic() > until:
            raise CapReached()
        x[j] = render_one(RENDER, inputs, kind, int(idx[j])).astype(np.float16)
    with concurrent.futures.ThreadPoolExecutor(threads or RENDER_THREADS) as pool:
        for _ in pool.map(one, range(len(idx))):
            pass
    x.flush()
    sha = RENDER.x_sha256(x)
    del x
    return sha

def open_set(RENDER, inputs, sets, cache, name):
    kind, idx = sets[name]
    s = set_meta(RENDER, inputs, kind, idx)
    s['x'] = np.load(str(cache / (name + '.npy')), mmap_mode='r', allow_pickle=False)
    if s['x'].shape != (len(idx), IN_CHANNELS, STAMP, STAMP) or s['x'].dtype != np.float16:
        raise ValueError('Rendered set %s has the wrong shape' % name)
    return s

def concat(parts):
    return {k: np.concatenate([np.asarray(s[k]) for s in parts]) for k in SET_KEYS}

def pretrain_batches(epoch, sizes):
    """The deterministic minibatch list of one pre-training epoch: shards in a seeded order, a seeded permutation inside
    each, BATCH stamps per step (a shard's remainder is dropped), and a dihedral view (0-7) per stamp."""
    rng = np.random.default_rng([SEED_TRAIN, 1, epoch])
    out = []
    for si in rng.permutation(len(sizes)):
        perm = rng.permutation(sizes[si])
        for b in range(sizes[si] // BATCH):
            out.append((int(si), perm[b * BATCH:(b + 1) * BATCH], rng.integers(0, 8, BATCH)))
    return out

def finetune_batches(epoch, n_hard, n_sim):
    """One fine-tune epoch: every hard negative HARDNEG_REPEAT times, plus twice as many simulation stamps (half lens,
    half normal by construction of the shards) drawn without replacement; shuffled; ('h' or 's', index) per item."""
    rng = np.random.default_rng([SEED_TRAIN, 2, epoch])
    hard = [('h', i) for i in range(n_hard) for _ in range(HARDNEG_REPEAT)]
    sims = [('s', int(i)) for i in rng.choice(n_sim, size=min(n_sim, 2 * len(hard)), replace=False)]
    items = hard + sims
    order = rng.permutation(len(items))
    items = [items[i] for i in order]
    return [(items[b * BATCH:(b + 1) * BATCH], rng.integers(0, 8, BATCH)) for b in range(len(items) // BATCH)]

def lr_at(phase, step, total, per_epoch):
    if phase == 'pretrain':
        warm = WARMUP_EPOCHS * per_epoch
        if step < warm:
            return PRETRAIN_LR * (step + 1) / warm
        frac = min(1.0, (step - warm) / max(1, total - warm))
        return PRETRAIN_LR * 0.5 * (1 + math.cos(math.pi * frac))
    return FINETUNE_LR * 0.5 * (1 + math.cos(math.pi * min(1.0, step / max(1, total))))

def auc(pos, neg):
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    if not len(pos) or not len(neg):
        return None
    s = np.concatenate([pos, neg])
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2.0) / (len(pos) * len(neg)))

def recall_at_fpr(pos, neg, fpr):
    """Threshold = the (k+1)-th highest negative score, k = floor(fpr * n_neg): at most k negatives score above it."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    k = int(math.floor(fpr * len(neg)))
    srt = np.flip(np.sort(neg))
    thr = float(srt[k]) if k < len(srt) else float('-inf')
    return dict(fpr_target=fpr, n_neg=int(len(neg)), allowed_fp=k, resolvable=k >= 1, threshold=thr,
                fp=int((neg > thr).sum()), recall=float((pos > thr).mean()) if len(pos) else None, n_pos=int(len(pos)))

def calibration(p, y):
    """Reliability of P(lens) against lens (1) / normal (0), CAL_BINS equal-width bins; Brier score; ECE. The set is
    balanced, so these probabilities are calibrated to a 50% prior, not to the real lens base rate."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    edges = np.linspace(0, 1, CAL_BINS + 1)
    k = np.clip(np.digitize(p, edges) - 1, 0, CAL_BINS - 1)
    bins, ece = [], 0.0
    for b in range(CAL_BINS):
        m = k == b
        n = int(m.sum())
        if n:
            ece += n / len(p) * abs(float(y[m].mean()) - float(p[m].mean()))
        bins.append(dict(lo=float(edges[b]), hi=float(edges[b + 1]), n=n, mean_p=float(p[m].mean()) if n else None,
                         frac_lens=float(y[m].mean()) if n else None))
    return dict(bins=bins, brier=float(np.mean((p - y) ** 2)), ece=float(ece), n=int(len(p)), prior='0.5 (balanced set)')

def val_metrics(prob, shard):
    """Lens (class 2) against normal (class 0) on the held-out simulation split, scored by P(lens)."""
    y, p = shard['y'], prob[:, 2]
    pos, neg = p[y == 2], p[y == 0]
    lab = y[(y == 2) | (y == 0)]
    out = dict(n_lens=int(len(pos)), n_normal=int(len(neg)), auc=auc(pos, neg),
               recall_at_fpr=[recall_at_fpr(pos, neg, f) for f in FPR_POINTS],
               calibration=calibration(p[(y == 2) | (y == 0)], (lab == 2).astype(float)),
               loss=float(-np.mean(np.log(np.clip(prob[np.arange(len(y)), np.clip(y, 0, NUM_CLASSES - 1)], 1e-12, 1)))))
    thr = recall_at_fpr(pos, neg, FPR_POINTS[0])['threshold']
    te = shard['theta_e'][y == 2]
    out['recall_by_theta_e_at_fpr_1e-2'] = [
        dict(lo=THETA_BINS[i], hi=THETA_BINS[i + 1], n=int(((te >= THETA_BINS[i]) & (te < THETA_BINS[i + 1])).sum()),
             recall=float((pos[(te >= THETA_BINS[i]) & (te < THETA_BINS[i + 1])] > thr).mean())
             if ((te >= THETA_BINS[i]) & (te < THETA_BINS[i + 1])).any() else None)
        for i in range(len(THETA_BINS) - 1)]
    return out

def sep_as(ra, dec, ra0, dec0):
    return np.hypot((np.asarray(ra) - ra0) * np.cos(np.radians(dec0)), np.asarray(dec) - dec0) * 3600.0

def eclipse_report(ecl, prob_ecl, field, prob_field):
    """Each ECLIPSE lens (never trained on): P(lens), P(contaminant), and its rank among the field hosts, leaving out
    the field hosts within ECL_EXCLUDE_AS of that lens (its own host among them). k of n at the field's top 1% / 0.1%."""
    rows = []
    fp = prob_field[:, 2] if prob_field is not None else None
    for i in range(len(ecl['y'])):
        row = dict(uid=str(ecl['uid'][i]), cell=str(ecl['cell'][i]), label=int(ecl['label'][i]),
                   p_lens=float(prob_ecl[i, 2]), p_contam=float(prob_ecl[i, 1]))
        if fp is not None and len(fp):
            far = sep_as(field['ra'], field['dec'], float(ecl['ra'][i]), float(ecl['dec'][i])) >= ECL_EXCLUDE_AS
            row.update(field_hosts_compared=int(far.sum()), left_out_near=int((~far).sum()),
                       field_fraction_above=float((fp[far] > row['p_lens']).mean()) if far.any() else None)
        rows.append(row)
    out = dict(lenses=rows, n=len(rows))
    if fp is not None and len(fp) and rows:
        for q in (0.01, 0.001):
            out['k_in_field_top_%g' % q] = int(sum(1 for r in rows if r.get('field_fraction_above') is not None
                                                   and r['field_fraction_above'] < q))
    return out

# ---- torch-side helpers ----
def device_tensors(torch, device):
    scale = np.array(list(NORM_SCALE) * 2, np.float32).reshape(1, IN_CHANNELS, 1, 1)
    return torch.from_numpy(scale).to(device)

def prepare(torch, device, scale, xb):
    """float16 stamps -> float32 on the device, asinh-stretched per band (raw and subtracted share a band's scale).
    asinh is written with sign, log and sqrt only."""
    u = torch.from_numpy(np.ascontiguousarray(xb)).to(device).to(torch.float32) / scale
    return torch.sign(u) * torch.log(u.abs() + torch.sqrt(u * u + 1.0))

def view(torch, x, k):
    """Dihedral view k (0-7) of a (C, H, W) or (B, C, H, W) tensor: k >= 4 flips the last axis, then k % 4 quarter turns."""
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
    return torch.rot90(x, int(k % 4), dims=(-2, -1)) if k % 4 else x

def augment(torch, x, ks):
    return torch.stack([view(torch, x[i], int(ks[i])) for i in range(x.shape[0])])

def predict(torch, model, device, scale, x, until, tta):
    """Softmax probabilities, float64 numpy (N, NUM_CLASSES); with tta, the mean over the 8 dihedral views."""
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(x), EVAL_BATCH):
            if time.monotonic() > until:
                raise CapReached()
            xb = prepare(torch, device, scale, x[i:i + EVAL_BATCH])
            views = range(TTA) if tta else (0,)
            p = sum(torch.softmax(model(view(torch, xb, k)), 1) for k in views) / len(views)
            out.append(p.to('cpu').numpy().astype(np.float64))
    return np.concatenate(out) if out else np.zeros((0, NUM_CLASSES))

def model_arrays(model):
    return {k: v.detach().to('cpu').numpy().copy() for k, v in model.state_dict().items()}

def optim_arrays(model, opt):
    out = {}
    for name, p in model.named_parameters():
        buf = opt.state.get(p, {}).get('momentum_buffer')
        out['momentum.' + name] = (buf.detach().to('cpu').numpy().copy() if buf is not None
                                   else np.zeros(tuple(p.shape), np.float32))
    return out

def load_model(torch, model, arrays):
    sd = model.state_dict()
    with torch.no_grad():
        for k, t in sd.items():
            t.copy_(torch.from_numpy(arrays[k]).to(t.device))

def load_optim(torch, model, opt, arrays):
    for name, p in model.named_parameters():
        opt.state[p]['momentum_buffer'] = torch.from_numpy(arrays['momentum.' + name].copy()).to(p.device)

def check_live_state(model):
    got = {k: (list(v.shape), {'torch.float32': '<f4', 'torch.int64': '<i8'}.get(str(v.dtype), str(v.dtype)))
           for k, v in model.state_dict().items()}
    want = {k: (list(s), d) for k, (s, d) in EXPECTED_STATE.items()}
    if got != want:
        raise RuntimeError('Live model state differs from EXPECTED_STATE')


# ---- TRAIN_CORE body (runner lines 1824 to 2105) ----
def run_train(plan_path):
    import importlib.util
    import platform
    P = json.loads(Path(plan_path).read_text())
    started = time.monotonic()
    until, train_until = started + P['cap_s'], started + P['train_s']
    phase, data = P['phase'], Path(P['data'])
    SM = P.get('smoke')  # smoke mode (driver SMOKE): fewer rows and epochs, its own digest; None in full mode
    digest = SMOKE_DATA_DIGEST if SM else DATA_DIGEST
    pre_epochs = SM['pretrain_epochs'] if SM else PRETRAIN_EPOCHS
    ft_epochs = SM['finetune_epochs'] if SM else FINETUNE_EPOCHS
    R.update(phase=phase, seed=SEED_TRAIN, cap_s=P['cap_s'], train_s=P['train_s'], batch_size=BATCH, dtype='float32',
             threads_env=CPU_THREADS, data_digest=digest, stopped_at_cap=False, nonfinite=False, finished=False,
             steps_this_window=0, epochs_this_window=0, smoke=bool(SM))
    R['jinja2_importable'] = importlib.util.find_spec('jinja2') is not None
    R['markupsafe_importable'] = importlib.util.find_spec('markupsafe') is not None
    R['mac_ver'] = platform.mac_ver()[0]
    R['machine'] = platform.machine()
    compiler_dirs_setup(P['cache'])  # Security (12 Dec, restated) d: before torch is imported
    os.environ['TORCHDYNAMO_DISABLE'] = '1'  # Security (12 Dec): set in the stage before torch is imported
    R['torchdynamo_disable'] = os.environ.get('TORCHDYNAMO_DISABLE')
    t = time.monotonic()
    import torch
    R['import_torch_s'] = round(time.monotonic() - t, 3)
    stub_compile_entry_points(torch)  # Security (12 Dec): before any job code uses torch
    R['jinja2_loaded_by_import'] = 'jinja2' in sys.modules
    R['torch_version'] = str(torch.__version__)
    R['torch_inside_venv'] = Path(torch.__file__).resolve().is_relative_to(site_dir)
    R['mps_built'] = bool(torch.backends.mps.is_built())
    R['mps_available'] = bool(torch.backends.mps.is_available())
    torch.set_num_threads(CPU_THREADS)
    R['cpu_threads'] = torch.get_num_threads()
    torch.manual_seed(SEED_TRAIN)
    torch.set_default_dtype(torch.float32)
    torch.set_float32_matmul_precision('highest')
    device = 'mps' if R['mps_available'] else 'cpu'
    R['fallback_reason'] = None if device == 'mps' else 'mps not available'
    compile_guard_probe(torch, device, P['out'])  # review 2 M1, Security (12 Dec): before any rendering
    import cnn_render as RENDER  # the pinned renderer, from the verified private copy (work)
    R['render_version'] = RENDER.VERSION
    cache = Path(P['cache'])
    inputs = load_inputs(data, P['files'])
    reference_check(RENDER, inputs)
    sets = set_rows(inputs)
    if SM:
        sets, need = smoke_need(phase, sets, SM)
    else:
        need = phase_sets(phase, sets)
    t = time.monotonic()
    R['render_sha256'], R['render_n'], R['render_threads'] = {}, {}, RENDER_THREADS
    for name in need:
        kind, idx = sets[name]
        # review 1 A5: rendering stops at train_until (the training cap), not at the stage cap
        R['render_sha256'][name] = render_set(RENDER, inputs, kind, idx, cache / (name + '.npy'), train_until)
        R['render_n'][name] = int(len(idx))
    R['render_s'] = round(time.monotonic() - t, 1)
    get = lambda name: open_set(RENDER, inputs, sets, cache, name)  # noqa: E731
    train_names = [n for n in need if n.startswith('train-')]
    val_names = [n for n in need if n.startswith('val-')]
    val = concat([get(n) for n in val_names]) if val_names else None
    R['n_val'] = 0 if val is None else int(len(val['y']))
    probe = val if val is not None else get(need[0])
    render_record = dict(sha256=R['render_sha256'], n=R['render_n'], seconds=R['render_s'], threads=RENDER_THREADS,
                         reference=R.get('reference'))
    ck = P.get('checkpoint') or {}
    ckdir = Path(P.get('checkpoint_dir') or data)  # smoke mode: the sub-stage's staged checkpoint folder
    init = {role: load_npz(str(ckdir / name), EXPECTED_MOMENTUM if role == 'optim' else EXPECTED_STATE)
            for role, name in ck.get('arrays', {}).items()}
    out = Path(P['out'])

    def setup(dev):
        torch.manual_seed(SEED_TRAIN)
        m = build_model(torch)
        check_live_state(m)
        if 'weights' in init:
            load_model(torch, m, init['weights'])
        m = m.to(dev)
        lr0 = PRETRAIN_LR if phase == 'pretrain' else FINETUNE_LR
        o = torch.optim.SGD(m.parameters(), lr=lr0, momentum=MOMENTUM, weight_decay=WEIGHT_DECAY)
        if phase == 'pretrain' and 'optim' in init:
            load_optim(torch, m, o, init['optim'])
        return m, o, device_tensors(torch, dev)
    model, opt, scale = setup(device)
    if device == 'mps':  # CNN_COSTING risk: compare MPS and CPU outputs on a fixed minibatch before trusting a long run
        try:
            cpu_model, _, cpu_scale = setup('cpu')
            a = predict(torch, model, 'mps', scale, probe['x'][:16], until, False)
            b = predict(torch, cpu_model, 'cpu', cpu_scale, probe['x'][:16], until, False)
            R['mps_cpu_max_abs_diff_prob'] = float(np.abs(a - b).max())
            del cpu_model
        except CapReached:
            raise
        except Exception as err:
            R['mps_error'] = (type(err).__name__ + ': ' + str(err))[:300]
            R['fallback_reason'] = 'mps error in the MPS/CPU check'
            device = 'cpu'
            model, opt, scale = setup(device)
    R['device'] = device
    loss_fn = torch.nn.CrossEntropyLoss()
    curves = dict(phase=phase, epochs=[], resumed_from=ck.get('position'))
    meta = ck.get('meta') or {}
    best = dict(arrays=init.get('best'), epoch=(meta.get('best') or {}).get('epoch'),
                val_loss=(meta.get('best') or {}).get('val_loss'))
    epoch0 = int(meta.get('epoch', 0)) if phase == 'pretrain' else 0
    step0 = int(meta.get('step', 0)) if phase == 'pretrain' else 0
    epoch, step_in_epoch = epoch0, step0

    def train_steps(batches, fetch, per_epoch, total, base):
        """Run batches from step_in_epoch on; returns (completed, losses, correct, seen): whether all its steps ran,
        the per-step losses, and the counts of correctly classified and seen stamps (review 1 A4)."""
        nonlocal model, opt, scale, device, step_in_epoch
        losses, correct, seen = [], 0, 0
        model.train()
        for b in range(step_in_epoch, len(batches)):
            if time.monotonic() > train_until:
                R['stopped_at_cap'] = True
                return False, losses, correct, seen
            xb, yb, ks = fetch(batches[b])
            lr = lr_at(phase, base + b, total, per_epoch)
            for g in opt.param_groups:
                g['lr'] = lr
            x = augment(torch, prepare(torch, device, scale, xb), ks)
            y = torch.from_numpy(yb.astype(np.int64)).to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = loss_fn(logits, y)
            loss.backward()
            opt.step()
            value = float(loss.detach().to('cpu'))
            if not math.isfinite(value):
                R['nonfinite'] = True
                raise RuntimeError('Non-finite training loss at epoch %d step %d' % (epoch, b))
            losses.append(value)
            correct += int((logits.detach().argmax(1) == y).sum().to('cpu'))
            seen += len(yb)
            step_in_epoch = b + 1
            R['steps_this_window'] += 1
        return True, losses, correct, seen

    def save_checkpoint(finished):
        files = dict(weights=save_npz(str(out / 'weights.npz'), model_arrays(model)),
                     optim=save_npz(str(out / 'optim.npz'), optim_arrays(model, opt)))
        files['best'] = save_npz(str(out / 'best.npz'), best['arrays'] if best['arrays'] is not None
                                 else model_arrays(model))
        for role, name in (('weights', 'cnn-train-weights.npz'), ('optim', 'cnn-train-optim.npz'),
                           ('best', 'cnn-train-best.npz')):
            files[role]['name'] = name
        body = dict(format=CKPT_FORMAT, pin_commit=PIN_COMMIT, scope_record_sha256=SCOPE_RECORD_SHA256,
                    data_digest=digest, model=MODEL_SPEC, phase=phase, pretrain_epochs=pre_epochs,
                    finetune_epochs=ft_epochs, epoch=epoch, step=step_in_epoch, finished=finished,
                    best=dict(epoch=best['epoch'], val_loss=best['val_loss']), device=device, files=files)
        if SM:
            body['smoke'] = True
        write_json(str(out / 'checkpoint.json'), body)
        R.update(epoch=epoch, step=step_in_epoch, finished=finished, best_epoch=best['epoch'],
                 best_val_loss=best['val_loss'])

    if phase == 'pretrain':
        sizes = [len(sets[n][1]) for n in train_names]
        per_epoch = sum(k // BATCH for k in sizes)
        total = pre_epochs * per_epoch
        R.update(n_train=int(sum(sizes)), steps_per_epoch=per_epoch, start_epoch=epoch0, start_step=step0)
        loaded = {}
        def fetch(item):
            si, idx, ks = item
            if si not in loaded:
                loaded.clear()
                loaded[si] = get(train_names[si])
            s = loaded[si]
            return s['x'][idx], s['y'][idx], ks
        while epoch < pre_epochs:
            t0 = time.monotonic()
            done, losses, correct, seen = train_steps(pretrain_batches(epoch, sizes), fetch, per_epoch, total,
                                                      epoch * per_epoch)
            if not done:
                break
            prob = predict(torch, model, device, scale, val['x'], until, False)
            vm = val_metrics(prob, val)
            row = dict(epoch=epoch + 1, train_loss=float(np.mean(losses)) if losses else None,
                       train_acc=correct / seen if seen else None, lr_end=opt.param_groups[0]['lr'],
                       val_loss=vm['loss'], val_auc=vm['auc'], val_recall_at_fpr_1e2=vm['recall_at_fpr'][0]['recall'],
                       seconds=round(time.monotonic() - t0, 1))
            curves['epochs'].append(row)
            epoch, step_in_epoch = epoch + 1, 0
            R['epochs_this_window'] += 1
            if best['val_loss'] is None or vm['loss'] < best['val_loss']:
                best.update(arrays=model_arrays(model), epoch=epoch, val_loss=vm['loss'])
            save_checkpoint(epoch >= pre_epochs)
            write_json(str(out / 'curves.json'), curves)
            if SM and R['epochs_this_window'] >= SM['epochs_per_window']:
                R['smoke_window_stop'] = True  # smoke mode: this sub-stage's epochs are done
                break
        save_checkpoint(epoch >= pre_epochs)
        write_json(str(out / 'curves.json'), curves)
        final = best['arrays'] if best['arrays'] is not None else model_arrays(model)
        load_model(torch, model, final)
        metrics = dict(phase=phase, model='best (lowest validation loss)', best_epoch=best['epoch'],
                       val=val_metrics(predict(torch, model, device, scale, val['x'], until, True), val), tta=TTA,
                       render=render_record)
        write_json(str(out / 'metrics.json'), metrics)
        write_json(str(out / 'scores.json'), dict(phase=phase, field=[], note='no scoring in the pretrain phase'))
        R['finished_metrics'] = True
        return
    ecl = get('eclipse') if 'eclipse' in need else None
    field_names = [n for n in need if n.startswith('field-')]
    pre_ecl = None
    if phase == 'finetune':
        pool = concat([get(n) for n in train_names])
        hard = get('hardneg')
        if set(np.unique(hard['y']).tolist()) != {1} or not set(np.unique(pool['y']).tolist()) <= {0, 2}:
            raise ValueError('Fine-tune labels are not as pinned')
        R.update(n_hardneg=int(len(hard['y'])), n_ft_pool=int(len(pool['y'])))
        pre_ecl = predict(torch, model, device, scale, ecl['x'], until, True) if ecl is not None else None
        n_items = len(finetune_batches(0, len(hard['y']), len(pool['y'])))
        total = ft_epochs * n_items
        R['steps_per_epoch'] = n_items
        def fetch(item):
            pairs, ks = item
            xb = np.stack([hard['x'][i] if w == 'h' else pool['x'][i] for w, i in pairs])
            yb = np.array([1 if w == 'h' else int(pool['y'][i]) for w, i in pairs], np.int64)
            return xb, yb, ks
        while epoch < ft_epochs:
            t0 = time.monotonic()
            batches = [(pairs, ks) for pairs, ks in finetune_batches(epoch, len(hard['y']), len(pool['y']))]
            done, losses, correct, seen = train_steps(batches, fetch, n_items, total, epoch * n_items)
            if not done:
                break
            prob = predict(torch, model, device, scale, val['x'], until, False)
            vm = val_metrics(prob, val)
            curves['epochs'].append(dict(epoch=epoch + 1, train_loss=float(np.mean(losses)) if losses else None,
                                         train_acc=correct / seen if seen else None, lr_end=opt.param_groups[0]['lr'],
                                         val_loss=vm['loss'], val_auc=vm['auc'],
                                         seconds=round(time.monotonic() - t0, 1)))
            epoch, step_in_epoch = epoch + 1, 0
            R['epochs_this_window'] += 1
            write_json(str(out / 'curves.json'), curves)
        best.update(arrays=model_arrays(model), epoch=epoch, val_loss=curves['epochs'][-1]['val_loss']
                    if curves['epochs'] else None)  # fine-tune keeps its final weights (no selection on validation)
        save_checkpoint(epoch >= ft_epochs)
        write_json(str(out / 'curves.json'), curves)
    else:
        R['steps_per_epoch'] = 0
        write_json(str(out / 'curves.json'), dict(phase='score', epochs=[]))  # review 1 F3: score trains no epoch
    field = concat([get(n) for n in field_names]) if field_names else None
    prob_field = predict(torch, model, device, scale, field['x'], until, True) if field is not None else None
    prob_ecl = predict(torch, model, device, scale, ecl['x'], until, True) if ecl is not None else None
    metrics = dict(phase=phase, model='final' if phase == 'finetune' else 'init checkpoint', tta=TTA,
                   render=render_record)
    if val is not None:
        metrics['val'] = val_metrics(predict(torch, model, device, scale, val['x'], until, True), val)
    if ecl is not None:
        metrics['eclipse_leave_one_out'] = eclipse_report(ecl, prob_ecl, field, prob_field)
        if phase == 'finetune' and pre_ecl is not None:
            metrics['eclipse_before_finetune'] = eclipse_report(ecl, pre_ecl, None, None)
    if phase == 'finetune':
        ph = predict(torch, model, device, scale, hard['x'], until, True)
        metrics['hardneg_in_sample'] = dict(n=int(len(ph)), mean_p_contam=float(ph[:, 1].mean()),
                                            mean_p_lens=float(ph[:, 2].mean()))
    write_json(str(out / 'metrics.json'), metrics)
    rows = [] if field is None else [[str(field['cell'][i]), int(field['label'][i]), round(float(prob_field[i, 2]), 5),
                                      round(float(prob_field[i, 1]), 5)] for i in range(len(field['y']))]
    write_json(str(out / 'scores.json'), dict(phase=phase, columns=['cell', 'label', 'p_lens', 'p_contam'], field=rows,
                                              n=len(rows)))
    R['n_field_scored'] = len(rows)
    R['n_eclipse_scored'] = 0 if ecl is None else int(len(ecl['y']))
    if phase == 'score':
        R['finished'] = True
    R['finished_metrics'] = True

def note_failure(err):
    R['error'] = (type(err).__name__ + ': ' + str(err))[:300]
    missing = getattr(err, 'name', None) if isinstance(err, ImportError) else None
    if isinstance(missing, str):
        R['missing_module'] = missing[:100]
    root = (missing or '').split('.')[0]
    R['needs_held_back'] = root in HELD_BACK or any(h in str(err) for h in HELD_BACK)

def write_result(path):
    raw = json.dumps(R, default=str).encode('utf8')
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, 'O_NOFOLLOW', 0), 0o600)
    with os.fdopen(fd, 'wb') as stream:
        stream.write(raw)
