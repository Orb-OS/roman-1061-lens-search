"""SIE (+external shear) ray-tracing with an elliptical Gaussian source; no-lens Gaussian model. Arcsec units."""
import numpy as np
from scipy import ndimage


def sie_alpha(x, y, theta_e, q, phi):
    """Deflection of an SIE with kappa = theta_e / (2 sqrt(q x'^2 + y'^2 / q)) (intermediate-axis normalisation),
    major axis along x' at position angle phi (radians, from +x towards +y). Keeton (2001) form."""
    q = min(max(q, 1e-3), 0.9999)
    c, s = np.cos(phi), np.sin(phi)
    xp = c * x + s * y
    yp = -s * x + c * y
    b = theta_e * np.sqrt(q)               # kappa = b / (2 sqrt(q^2 x'^2 + y'^2))
    psi = np.sqrt(q * q * xp * xp + yp * yp) + 1e-12
    f = np.sqrt(1 - q * q)
    axp = b / f * np.arctan(f * xp / psi)
    ayp = b / f * np.arctanh(np.clip(f * yp / psi, -0.999999, 0.999999))
    return c * axp - s * ayp, s * axp + c * ayp


def sie_kappa(x, y, theta_e, q, phi):
    c, s = np.cos(phi), np.sin(phi)
    xp = c * x + s * y
    yp = -s * x + c * y
    return theta_e / (2 * np.sqrt(q * xp * xp + yp * yp / q) + 1e-12)


def selftest():
    """Check div(alpha) = 2 kappa numerically, and the SIS limit."""
    h = 1e-4
    rng = np.random.default_rng(1)
    worst = 0.0
    for _ in range(200):
        x, y = rng.uniform(-2, 2, 2)
        te, q, phi = rng.uniform(0.5, 2), rng.uniform(0.3, 0.95), rng.uniform(0, np.pi)
        ax1, _ = sie_alpha(x + h, y, te, q, phi)
        ax0, _ = sie_alpha(x - h, y, te, q, phi)
        _, ay1 = sie_alpha(x, y + h, te, q, phi)
        _, ay0 = sie_alpha(x, y - h, te, q, phi)
        div = (ax1 - ax0) / (2 * h) + (ay1 - ay0) / (2 * h)
        worst = max(worst, abs(div / (2 * sie_kappa(x, y, te, q, phi)) - 1))
    ax, ay = sie_alpha(1.0, 0.0, 1.3, 0.9999, 0.0)
    return worst, (ax, ay)


class Grid:
    def __init__(self, shape, cx, cy, pix, box, os=2):
        """box = (y0, y1, x0, x1) pixel bounds of the modelled sub-image; os = oversampling factor."""
        y0, y1, x0, x1 = box
        self.box, self.os = box, os
        ny, nx = y1 - y0, x1 - x0
        self.shape = (ny, nx)
        yy, xx = np.mgrid[0:ny * os, 0:nx * os]
        self.tx = (x0 + (xx + 0.5) / os - 0.5 - cx) * pix
        self.ty = (y0 + (yy + 0.5) / os - 0.5 - cy) * pix
        self.pix = pix

    def bin(self, a):
        ny, nx = self.shape
        return a.reshape(ny, self.os, nx, self.os).mean(axis=(1, 3))


def gauss_src(bx, by, x0, y0, sig, q, phi):
    c, s = np.cos(phi), np.sin(phi)
    u = (bx - x0) * c + (by - y0) * s
    v = (-(bx - x0) * s + (by - y0) * c) / q
    return np.exp(-0.5 * (u * u + v * v) / (sig * sig))


def lens_image(g, p, psf_sig_px, shear=True):
    """p = [theta_e, q, phi, (g1, g2), bx, by, sig, qs, phis]; returns unit-amplitude PSF-convolved image."""
    te, q, phi = p[0], p[1], p[2]
    k = 3
    if shear:
        g1, g2 = p[3], p[4]
        k = 5
    else:
        g1 = g2 = 0.0
    bx0, by0, sig, qs, phs = p[k:k + 5]
    ax, ay = sie_alpha(g.tx, g.ty, te, q, phi)
    bx = g.tx - ax - (g1 * g.tx + g2 * g.ty)
    by = g.ty - ay - (g2 * g.tx - g1 * g.ty)
    img = g.bin(gauss_src(bx, by, bx0, by0, sig, qs, phs))
    return ndimage.gaussian_filter(img, psf_sig_px)


def source_image(g, p, psf_sig_px):
    """No-lens model: p = [x0, y0, sig, q, phi] in arcsec relative to host centre."""
    img = g.bin(gauss_src(g.tx, g.ty, *p))
    return ndimage.gaussian_filter(img, psf_sig_px)


if __name__ == "__main__":
    print(selftest())
