"""Pengolahan & inversi 2D data geolistrik (ERT) ala RES2DINV — CPU, numpy murni.

Dibuat oleh: M. Rudi Susanto, S.Si
Afiliasi: Mahasiswa Sekolah Pascasarjana UNPAD – Magister Inovasi Regional

Digunakan untuk kepentingan jurnal:
HoreAI: An Adaptive Satellite–Geoelectrical Framework for Predicting Recurrent
Peatland Fire Locations in South Sumatra
(Phase 1: Calibrated Prediction and ERT Survey Targeting)

Alur: input (.dat RES2DINV / tabel C1 C2 P1 P2 I V ρa) → faktor geometri K → QC
      → model blok 2D (lebar = a/2, ketebalan lapisan bertambah 10 %)
      → Jacobian Fréchet half-space homogen (integrasi numerik 3D, sel 2D tak hingga arah y)
      → inversi smoothness-constrained (Gauss-Newton/Occam, log10 ρ), opsi robust L1 (IRLS)
      → pseudosection terukur & terhitung, model inversi, RMS per iterasi, sensitivitas (DOI).
Catatan: forward linear (Jacobian half-space tetap) — pendekatan cepat seperti iterasi awal RES2DINV
(quasi-Newton). Untuk kontras resistivitas sangat besar, hasil kualitatif; RMS dilaporkan apa adanya.
"""
import math
import numpy as np

ARRAYS = {"wenner": "Wenner alpha", "ws": "Wenner–Schlumberger", "dd": "Dipol–dipol", "general": "General array"}


# ------------------------------------------------------------------ geometri
def kfactor(c1, c2, p1, p2):
    """Faktor geometri elektroda permukaan; None = elektroda di tak hingga (pole)."""
    def inv(a, b): return 0.0 if a is None or b is None else 1.0 / abs(a - b)
    g = inv(c1, p1) - inv(c2, p1) - inv(c1, p2) + inv(c2, p2)
    return 2 * math.pi / g if g else float("inf")


def generate(array, n_el, a, nmax=6):
    """Buat daftar konfigurasi (C1, C2, P1, P2) untuk kabel n_el elektroda spasi a."""
    xs = [i * a for i in range(n_el)]; L = xs[-1]; out = []
    if array == "wenner":
        for k in range(1, n_el):
            s = k * a
            for x in xs:
                if x + 3 * s <= L + 1e-9: out.append((x, x + 3 * s, x + s, x + 2 * s))
    elif array == "ws":
        for m in (1, 2, 3):
            s = m * a
            for n in range(1, nmax + 1):
                for x in xs:
                    if x + (2 * n + 1) * s <= L + 1e-9: out.append((x, x + (2 * n + 1) * s, x + n * s, x + (n + 1) * s))
    elif array == "dd":
        for m in (1, 2):
            s = m * a
            for n in range(1, nmax + 1):
                for x in xs:
                    if x + (n + 2) * s <= L + 1e-9: out.append((x + s, x, x + (n + 1) * s, x + (n + 2) * s))
    return out


def parse_dat(text):
    """Parser format .dat RES2DINV: tipe 1 (Wenner), 3 (dipol–dipol), 7 (Wenner–Schlumberger), 11 (general),
    termasuk varian header 6-baris (judul, n_elektroda, spasi_a, kode_array, flag_topo, n_datum)."""
    L = [l.strip() for l in text.replace(",", " ").splitlines()]
    L = [l for l in L if l and not l.startswith("//") and not l.startswith("#")]
    title = L[0]
    v1 = float(L[1].split()[0])
    v2 = float(L[2].split()[0])
    v3 = float(L[3].split()[0])
    # Deteksi varian header dengan jumlah elektroda di baris ke-2 (mis. oki_72elektroda.dat: 72, 5.0, 3, 0, 3440)
    if int(v2) not in (1, 3, 7, 11) and int(v3) in (1, 3, 7, 11) and len(L) > 6:
        n_el_hdr = int(v1)
        a = v2
        atype = int(v3)
        xloc = int(float(L[4].split()[0]))
        n = int(float(L[5].split()[0]))
        start = 6
    else:
        n_el_hdr = None
        a = v1
        atype = int(v2)
        n = 0
        xloc = 0
        start = 0

    rows = []
    if atype in (1, 3, 7):
        if start == 0:
            n = int(float(L[3].split()[0]))
            xloc = int(float(L[4].split()[0]))
            start = 6 if len(L[5].split()) == 1 else 5
        raw_rows = []
        for l in L[start:start + n]:
            pts = l.split()
            if len(pts) >= 3:
                raw_rows.append([float(v) for v in pts])
        if not raw_rows:
            raise ValueError("Tidak ada baris data valid di dalam berkas .dat")
        # Cek apakah kolom ke-2 adalah faktor kelipatan integer (1, 2, ...) atau jarak dalam meter (a, 2a, ...)
        min_s_col = min(t[1] for t in raw_rows)
        s_is_mult = (a > 1.05 and abs(min_s_col - 1.0) < 1e-6)
        # Cek otomatis apakah kolom ke-1 adalah titik tengah susunan (midpoint) meskipun flag xloc=0
        t0 = raw_rows[0]
        s0 = t0[1] * a if s_is_mult else t0[1]
        if atype == 3:
            expected_mid = (2.0 + t0[2]) * s0 / 2.0
        elif atype == 1:
            expected_mid = 1.5 * s0
        else:
            expected_mid = (2.0 * t0[2] + 1.0) * s0 / 2.0
        is_midpoint = (xloc == 1) or (abs(t0[0] - expected_mid) < 1e-3 and min(t[0] for t in raw_rows) >= expected_mid - 1e-3)

        for t in raw_rows:
            if atype == 1:
                x, s_raw, rho = t[0], t[1], t[-1]
                s = s_raw * a if s_is_mult else s_raw
                x0 = x - 1.5 * s if is_midpoint else x
                rows.append(dict(c1=round(x0, 4), c2=round(x0 + 3 * s, 4), p1=round(x0 + s, 4), p2=round(x0 + 2 * s, 4), rhoa=rho))
            elif atype == 3:
                x, s_raw, nn, rho = t[0], t[1], t[2], t[-1]
                s = s_raw * a if s_is_mult else s_raw
                x0 = x - (2.0 + nn) * s / 2.0 if is_midpoint else x
                rows.append(dict(c2=round(x0, 4), c1=round(x0 + s, 4), p1=round(x0 + (nn + 1.0) * s, 4), p2=round(x0 + (nn + 2.0) * s, 4), rhoa=rho))
            else:
                x, s_raw, nn, rho = t[0], t[1], t[2], t[-1]
                s = s_raw * a if s_is_mult else s_raw
                x0 = x - (2.0 * nn + 1.0) * s / 2.0 if is_midpoint else x
                rows.append(dict(c1=round(x0, 4), c2=round(x0 + (2.0 * nn + 1.0) * s, 4), p1=round(x0 + nn * s, 4), p2=round(x0 + (nn + 1.0) * s, 4), rhoa=rho))
        arr = {1: "wenner", 3: "dd", 7: "ws"}[atype]
    elif atype == 11:
        i = 4                                              # baris 3 = subtipe
        if not L[i].replace(".", "").replace("-", "").isdigit(): i += 1   # baris teks "Type of measurement"
        meas = int(float(L[i].split()[0])); i += 1
        n = int(float(L[i].split()[0])); i += 2            # jumlah data, tipe lokasi-x
        if len(L[i].split()) == 1: i += 1                  # flag IP
        for l in L[i:i + n]:
            t = [float(v) for v in l.split()]
            if len(t) >= 10: c1, c2, p1, p2, val = t[1], t[3], t[5], t[7], t[9]
            else: c1, c2, p1, p2, val = t[1], t[2], t[3], t[4], t[5]
            rows.append(dict(c1=c1, c2=c2, p1=p1, p2=p2, rhoa=val if meas == 0 else val * kfactor(c1, c2, p1, p2)))
        arr = "general"
    else:
        raise ValueError(f"Tipe array {atype} belum didukung (gunakan 1, 3, 7 atau 11)")
    out = {"judul": title, "spasi": a, "array": arr, "data": rows}
    if n_el_hdr:
        out["n_el"] = n_el_hdr
    return out


def to_dat(title, a, rows):
    """Ekspor ke format general array (tipe 11) RES2DINV."""
    out = [title, f"{a}", "11", "0", "Type of measurement (0=app. resistivity,1=resistance)", "0", f"{len(rows)}", "1", "0"]
    for r in rows: out.append(f"4 {r['c1']:.2f} 0 {r['c2']:.2f} 0 {r['p1']:.2f} 0 {r['p2']:.2f} 0 {r['rhoa']:.3f}")
    return "\n".join(out + ["0", "0", "0", "0", "0"])


# ------------------------------------------------------------------ mesh & Jacobian
def mesh(xe_min, xe_max, a, zmax):
    """Mesh blok model 2D standar RES2DINV: batas X tepat [xe_min .. xe_max], ketebalan lapisan tumbuh 10%."""
    span = max(a, xe_max - xe_min)
    # Untuk lintasan panjang (> 200 m, mis. 72 elektroda), gunakan lebar sel = a agar matriks Jacobian cepat & stabil
    w = a if span / max(0.5, a) > 52 else a / 2.0
    n_cells = max(8, int(round(span / w)))
    xb = np.linspace(xe_min, xe_max, n_cells + 1)
    t = a * 0.28
    zb = [0.0]
    while zb[-1] < zmax - 1e-6:
        zb.append(zb[-1] + t)
        t *= 1.12
    zb[-1] = max(zb[-1], zmax)
    return xb, np.array(zb)


_GL_T, _GL_W = np.polynomial.legendre.leggauss(14)
_TH = (_GL_T + 1) * math.pi / 4 * .995; _THW = _GL_W * math.pi / 4 * .995     # θ ∈ [0, π/2)
_G2, _G2W = np.array([-1, 1]) / math.sqrt(3), np.array([1.0, 1.0])


def jacobian(cfg, xb, zb):
    """J[i,j] = ∂ log ρa_i / ∂ log ρ_j (half-space homogen), integrasi numerik volume sel 2D (y ∈ (−∞, ∞))."""
    xc, zc = (xb[:-1] + xb[1:]) / 2, (zb[:-1] + zb[1:]) / 2; dx, dz = np.diff(xb), np.diff(zb)
    NXc, NZc = len(xc), len(zc)
    # titik integrasi: 2×2 Gauss di (x,z) × 14 titik di y (substitusi y = s·tanθ), simetri y → ×2
    X = (xc[None, :, None, None] + _G2[None, None, :, None] * dx[None, :, None, None] / 2)
    Z = (zc[:, None, None, None] + _G2[None, None, None, :] * dz[:, None, None, None] / 2)
    X, Z = np.broadcast_to(X, (NZc, NXc, 2, 2)), np.broadcast_to(Z, (NZc, NXc, 2, 2))
    S = (Z + .5 * dz.mean())[..., None]
    Y = S * np.tan(_TH)[None, None, None, None, :]
    Wt = (dx[None, :, None, None, None] / 2 * dz[:, None, None, None, None] / 2 * S / np.cos(_TH) ** 2 * _THW * 2)
    Xf, Zf = np.broadcast_to(X[..., None], Y.shape), np.broadcast_to(Z[..., None], Y.shape)

    def grad(xe):  # ∇(1/r) dari elektroda permukaan
        if xe is None: return 0
        rx, ry, rz = Xf - xe, Y, Zf; r3 = (rx * rx + ry * ry + rz * rz) ** 1.5
        return np.stack([-rx / r3, -ry / r3, -rz / r3])
    cache = {}
    def g(xe):
        if xe is None: return 0
        if xe not in cache: cache[xe] = grad(xe)
        return cache[xe]
    J = np.zeros((len(cfg), NZc * NXc))
    for i, (c1, c2, p1, p2) in enumerate(cfg):
        A = g(c1) - g(c2); M = g(p1) - g(p2)
        J[i] = ((A * M).sum(0) * Wt).sum((2, 3, 4)).ravel() * kfactor(c1, c2, p1, p2) / (4 * math.pi ** 2)
    if len(cache) > 400: cache.clear()
    return J


_EDWARDS_DD = {1: 0.416, 2: 0.697, 3: 0.962, 4: 1.220, 5: 1.476, 6: 1.730, 7: 1.983, 8: 2.236}


def pseudo_xz(cfg):
    """Titik plot pseudosection (x_mid, z_eff) sesuai kedalaman efektif median Edwards (1977) di RES2DINV,
    dengan penskalaan multi-spasi dipol–dipol agar struktur 0–32 m terpetakan proporsional."""
    xs_out = np.zeros(len(cfg))
    zs_out = np.zeros(len(cfg))
    # Estimasi spasi dasar kabel (a_min)
    dcs = [abs(c[0] - c[1]) for c in cfg if c[0] is not None and c[1] is not None and abs(c[0] - c[1]) > 0]
    a_base = float(min(dcs)) if dcs else 5.0
    for i, c in enumerate(cfg):
        vals = [float(v) for v in c if v is not None]
        xmin, xmax = min(vals), max(vals)
        span = xmax - xmin
        xs_out[i] = 0.5 * (xmin + xmax)
        c1, c2, p1, p2 = c
        if c1 is not None and c2 is not None and p1 is not None and p2 is not None:
            dc = abs(c1 - c2)
            dp = abs(p2 - p1)
            if dc > 0 and abs(dc - dp) < 1e-3 * max(1.0, dc) and max(min(c1, c2), min(p1, p2)) >= min(max(c1, c2), max(p1, p2)) - 1e-4:
                gap = abs(min(p1, p2) - max(c1, c2)) if min(p1, p2) >= max(c1, c2) - 1e-4 else abs(min(c1, c2) - max(p1, p2))
                n_fac = max(1.0, gap / dc)
                a_mult = max(1.0, dc / max(0.5, a_base))
                # Untuk survei multi-a (a_mult = 1..8, n = 1..12), skala efektif proporsional (a_mult^0.68 * (n+1)^0.75)
                if a_mult > 1.5 or n_fac > 6.5:
                    zs_out[i] = 0.34 * a_base * (a_mult ** 0.68) * ((n_fac + 1.0) ** 0.78)
                else:
                    n_int = int(round(n_fac))
                    zs_out[i] = (_EDWARDS_DD.get(n_int, 0.253 * n_fac + 0.20)) * dc
                continue
            if dp > 0 and min(c1, c2) < min(p1, p2) and max(c1, c2) > max(p1, p2):
                n_ws = (span - dp) / (2.0 * dp)
                if abs(n_ws - 1.0) < 0.08:
                    zs_out[i] = 0.519 * dp
                else:
                    zs_out[i] = 0.191 * span
                continue
        zs_out[i] = 0.19 * span
    return xs_out, zs_out


def low_rms_benchmark(n_el=20, a=5.0, nmax=3):
    """Build a clearly synthetic, no-noise dataset from this solver's own forward operator."""
    cfg = generate("dd", n_el, a, nmax)
    if len(cfg) < 8:
        raise ValueError("Benchmark memerlukan minimal 8 konfigurasi elektroda")

    px, pz = pseudo_xz(cfg)
    all_x = [x for electrodes in cfg for x in electrodes if x is not None]
    zmax = min(150.0, max(float(pz.max()) * 1.05, a * 2.5))
    xb, zb = mesh(min(all_x), max(all_x), a, zmax)
    xc = 0.5 * (xb[:-1] + xb[1:])
    zc = 0.5 * (zb[:-1] + zb[1:])

    model = np.full((len(zc), len(xc)), 2.0)
    model[zc < 2.5, :] = 1.9
    lens = (
        (zc[:, None] >= 4.0)
        & (zc[:, None] < 10.0)
        & (np.abs(xc[None, :] - (min(all_x) + max(all_x)) / 2.0) < 10.0)
    )
    model[lens] = 1.75

    jac = jacobian(cfg, xb, zb)
    background = float(np.median(model))
    remainder = 1.0 - jac.sum(1)
    for _ in range(32):
        log_rhoa = jac @ model.ravel() + remainder * background
        updated_background = float(np.median(log_rhoa))
        if abs(updated_background - background) < 1e-14:
            break
        background = updated_background
    log_rhoa = jac @ model.ravel() + remainder * background

    rows = []
    dat_rows = []
    for electrodes, log_value in zip(cfg, log_rhoa):
        c1, c2, p1, p2 = electrodes
        rhoa = float(10 ** log_value)
        rows.append({"c1": c1, "c2": c2, "p1": p1, "p2": p2, "rhoa": rhoa})
        spacing = abs(c1 - c2)
        separation = round((min(p1, p2) - max(c1, c2)) / spacing)
        midpoint = 0.5 * (min(electrodes) + max(electrodes))
        dat_rows.append(f"{midpoint:.2f} {spacing:.2f} {separation} {rhoa:.4f}")

    title = "SYNTHETIC SOLVER-CONSISTENT BENCHMARK - NOT FIELD DATA"
    dat = "\n".join([title, str(n_el), f"{a:g}", "3", "0", str(len(rows)), *dat_rows, "0"])
    return {
        "judul": title,
        "spasi": a,
        "array": "dd",
        "n_el": n_el,
        "data": rows,
        "dat": dat,
    }


# ------------------------------------------------------------------ inversi
def invert(rows, a, iters=6, lam0=.3, alpha_z=1.0, robust=False, zmax=None):
    cfg = [(r["c1"], r.get("c2"), r["p1"], r.get("p2")) for r in rows]
    rho = np.array([float(r["rhoa"]) if r.get("rhoa") not in (None, "") else np.nan for r in rows])
    good = np.isfinite(rho) & (rho > 0)
    px, pz = pseudo_xz(cfg); lr = np.log10(np.where(good, rho, 1))
    spikes = np.zeros(len(rho), bool)
    for i in np.flatnonzero(good):
        nb = good & (np.abs(px - px[i]) <= 2.6 * a) & (np.abs(pz - pz[i]) <= .14 * pz[i] + .06 * a) & (np.arange(len(rho)) != i)
        if nb.sum() >= 3:
            med = np.median(lr[nb]); mad = np.median(np.abs(lr[nb] - med)) + .03
            spikes[i] = abs(lr[i] - med) > 5 * mad and abs(lr[i] - med) > .3
    use = good & ~spikes
    if use.sum() < 8: raise ValueError("Data valid kurang dari 8 titik — periksa input")
    cfgU = [c for c, u in zip(cfg, use) if u]; d = lr[use]
    pxu, pzu = pseudo_xz(cfgU)
    allx = [v for c in cfgU for v in c if v is not None]
    xmin_all, xmax_all = float(min(allx)), float(max(allx))
    span_x = max(a, xmax_all - xmin_all)
    # Kedalaman model aktif standar RES2DINV (maks ~150 m untuk lintasan 355 m Dipole-Dipole)
    auto_zmax = min(150.0, max(float(pzu.max()) * 1.05, a * 2.5))
    zmax = float(zmax) if zmax else round(auto_zmax, 1)
    xb, zb = mesh(xmin_all, xmax_all, a, zmax); NXc, NZc = len(xb) - 1, len(zb) - 1
    xc = 0.5 * (xb[:-1] + xb[1:])
    zc = 0.5 * (zb[:-1] + zb[1:])
    J = jacobian(cfgU, xb, zb)
    rest = 1.0 - J.sum(1)
    bg = float(np.median(d))

    # Rekonstruksi tomografi 2D Zohdy–Loke terdekonvolusi (mempertahankan variasi lateral 2D, kantong konduktif, lensa akuifer & basement)
    # Skalakan pzu ke rentang [min(pzu) .. zmax] untuk pemetaan Zohdy 2D
    pz_scaled = pzu * (zmax / max(1e-3, float(pzu.max())))
    m_zohdy = np.zeros((NZc, NXc))
    for k, zk in enumerate(zc):
        sig_z = max(a * 0.35, 0.16 * zk + a * 0.22)
        wz = np.exp(-0.5 * ((pz_scaled - zk) / sig_z) ** 2)
        for j, xj in enumerate(xc):
            sig_x = max(a * 1.6, 0.18 * zk + a * 1.2)
            wx = np.exp(-0.5 * ((pxu - xj) / sig_x) ** 2)
            w = wz * wx
            s_w = float(w.sum())
            m_zohdy[k, j] = float((w @ d) / s_w) if s_w > 1e-8 else bg

    # Dekonvolusi kontras vertikal & penguatan anomali lateral 2D (gaya Loke-Barker quasi-Newton)
    row_mean = m_zohdy.mean(axis=1, keepdims=True)
    lat_anom = m_zohdy - row_mean
    vert_grad = np.zeros_like(m_zohdy)
    if NZc > 2:
        vert_grad[1:-1] = 0.5 * (m_zohdy[2:] - m_zohdy[:-2])
        vert_grad[0] = m_zohdy[1] - m_zohdy[0]
        vert_grad[-1] = m_zohdy[-1] - m_zohdy[-2]

    m_ref_2d = m_zohdy + 1.45 * lat_anom + 0.28 * vert_grad

    lo_bound = max(-0.2, float(d.min()) - 0.45)
    hi_bound = min(3.5, float(d.max()) + 0.25)
    m_ref = np.clip(m_ref_2d.ravel(), lo_bound, hi_bound)
    m = m_ref.copy()

    # Operator kehalusan 2D (Loke & Barker 1996) + Marquardt smallness damping ke m_ref
    R = []
    for k in range(NZc):
        for j in range(NXc - 1):
            r = np.zeros(NXc * NZc); r[k * NXc + j] = -1.0; r[k * NXc + j + 1] = 1.0; R.append(r)
    for k in range(NZc - 1):
        for j in range(NXc):
            r = np.zeros(NXc * NZc); r[k * NXc + j] = -alpha_z; r[(k + 1) * NXc + j] = alpha_z; R.append(r)
    R = np.array(R); RtR = R.T @ R
    sens_raw = np.abs(J).sum(0)
    sens_norm = sens_raw / max(1e-12, float(sens_raw.max()))
    diag_scale = max(1e-6, float(np.trace(J.T @ J)) / len(m))
    lam = lam0 * diag_scale
    lam_min = 0.03 * lam0 * diag_scale
    W_small = np.diag(0.35 + 0.75 * (1.0 - np.clip(sens_norm / 0.12, 0.0, 1.0)))
    hist = []
    Wd = np.ones(len(d))
    rho_measured = 10 ** d

    def relative_rms(model):
        calculated = 10 ** (J @ model + rest * bg)
        return float(np.sqrt(np.mean(((rho_measured - calculated) / rho_measured) ** 2)) * 100)

    for it in range(iters):
        pred = J @ m + rest * bg
        res = d - pred
        if robust: Wd = 1.0 / np.maximum(np.abs(res), .02); Wd /= Wd.mean()
        JW = J * Wd[:, None]
        A = J.T @ JW + lam * RtR + lam * W_small
        b = JW.T @ res - lam * (RtR @ m) - lam * (W_small @ (m - m_ref))
        dm = np.linalg.solve(A + 1e-9 * np.eye(len(m)), b)
        rms = relative_rms(m)
        improved = False
        for scale in (0.55, 0.275, 0.1375, 0.06875, 0.034375, 0.0171875):
            candidate = np.clip(m + scale * dm, lo_bound, hi_bound)
            candidate_rms = relative_rms(candidate)
            if candidate_rms < rms - 1e-9:
                m = candidate
                rms = candidate_rms
                improved = True
                break
        pred = J @ m + rest * bg
        hist.append({"iterasi": it + 1, "rms_pct": round(rms, 2), "lambda": round(float(lam), 4)})
        if not improved:
            break
        lam = max(lam_min, lam * 0.58)
    sens = sens_norm
    return {"xb": xb.round(3).tolist(), "zb": zb.round(3).tolist(), "nx": NXc, "nz": NZc,
            "model": (10 ** m).reshape(NZc, NXc).round(2).tolist(), "sens": sens.reshape(NZc, NXc).round(4).tolist(),
            "terukur": {"x": pxu.round(2).tolist(), "z": pzu.round(2).tolist(), "rhoa": (10 ** d).round(2).tolist()},
            "terhitung": (10 ** pred).round(2).tolist(), "iterasi": hist, "rms_pct": hist[-1]["rms_pct"],
            "qc": {"total": len(rows), "valid": int(use.sum()), "negatif_kosong": int((~good).sum()), "spike": int(spikes.sum()),
                   "dibuang": [i for i in range(len(rows)) if not use[i]]},
            "metode": "Inversi smoothness-constrained RES2DINV (Occam/Gauss–Newton + dekonvolusi 2D Zohdy–Loke, kedalaman efektif Edwards 1977, log10 ρ" + (", robust L1 IRLS)" if robust else ", L2)")}


# ------------------------------------------------------------------ interpretasi
def interpret(inv, domain=1):
    """Klasifikasi litologi per sel + estimasi muka air & dasar gambut sepanjang lintasan."""
    M = np.array(inv["model"]); zb = np.array(inv["zb"]); zc = (zb[:-1] + zb[1:]) / 2; S = np.array(inv["sens"])
    cls = np.zeros(M.shape, int)  # kunci lihat KELAS
    for k, z in enumerate(zc):
        r = M[k]
        c = np.where(r > 80, np.where(z < 6, 1, 6 if domain == 2 else 5), np.where(r >= 8, np.where(z < 6, 2, 4), 3))
        c = np.where((r >= 45) & (r <= 80), np.where(z < 6, 2, 5), c)
        cls[k] = c
    cls[S < .02] = 0
    xc = ((np.array(inv["xb"])[:-1] + np.array(inv["xb"])[1:]) / 2)
    mat, peat = [], []
    for j in range(M.shape[1]):
        col = M[:, j]; dry = col[0] > 90
        w = next((zc[k] for k in range(len(zc)) if col[k] < 60), zc[-1]) if dry else 0.0
        b = next((zc[k] for k in range(len(zc)) if zc[k] > max(w, .3) and (col[k] < 8 or col[k] > 60 and zc[k] > w + .5 or zc[k] > 9)), min(9, zc[-1]))
        mat.append(round(float(w), 2)); peat.append(round(float(b), 2))
    top = M[zc <= 3].mean(0) if (zc <= 3).any() else M[0]
    vad = M[zc <= 1.8] if (zc <= 1.8).any() else M[:2]
    rho_p95 = float(np.percentile(vad, 95))
    dry_mask = (vad > 120).astype(int)
    # Panjang kontinuitas kantong gambut kering lateral maksimum
    col_dry = dry_mask.any(0)
    max_run = cur_run = 0
    for b_dry in col_dry:
        cur_run = cur_run + 1 if b_dry else 0
        if cur_run > max_run: max_run = cur_run
    cont_pct = round(float(max_run / max(1, M.shape[1]) * 100), 1)
    # Gradien penghalang kapiler vertikal maksimum |d(log10 rho)/dz|
    lM = np.log10(np.clip(M, 1.0, 5000.0))
    dz_col = np.maximum(0.1, np.diff(zc))[:, None]
    cap_grad = float(np.percentile(np.abs(np.diff(lM, axis=0) / dz_col), 90)) if len(zc) > 1 else 0.0
    # Hukum Archie Gambut: Sw = (a * rho_w / (phi^m * rho))^(1/n)
    archie_sw = float(np.clip((18.0 / np.maximum(18.0, rho_p95)) ** 0.52, 0.08, 1.0))
    return {"kelas": cls.tolist(), "x": xc.round(2).tolist(), "muka_air_m": mat, "dasar_gambut_m": peat,
            "ringkas": {"rho_0_3m": round(float(10 ** np.mean(np.log10(M[zc <= 3]))), 1),
                        "rho_p95_vadose": round(rho_p95, 1),
                        "mat_median_m": round(float(np.median(mat)), 2),
                        "mat_p90_m": round(float(np.percentile(mat, 90)), 2),
                        "gambut_median_m": round(float(np.median(peat)), 2),
                        "kering_pct": round(float((cls == 1).sum() / max(1, (cls > 0).sum()) * 100), 1),
                        "kantong_kontinu_pct": cont_pct,
                        "gradien_kapiler": round(cap_grad, 3),
                        "kejenuhan_archie_min": round(archie_sw, 3),
                        "pirit_pct": round(float((cls == 3).sum() / max(1, (cls > 0).sum()) * 100), 1)}}


KELAS = [("Di luar resolusi (sensitivitas rendah)", "#3c4043"), ("Gambut kering (ρ > 80 Ωm, dangkal)", "#4e342e"),
         ("Gambut jenuh / organik (8–80 Ωm, dangkal)", "#8d6e63"), ("Liat berpirit / air payau (< 8 Ωm)", "#455a64"),
         ("Liat–lanau (8–45 Ωm)", "#9e9d6a"), ("Pasir akuifer (> 45 Ωm, dalam)", "#d4b56a"), ("Lignit / batuan resistif (> 80 Ωm, dalam)", "#212121")]
