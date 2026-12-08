# HoreAI ERT Inversi

Implementasi Python untuk pengolahan dan inversi 2D data geolistrik *Electrical Resistivity Tomography* (ERT).

## Identitas pencipta

- **Nama:** M. Rudi Susanto, S.Si
- **Afiliasi:** Mahasiswa Sekolah Pascasarjana UNPAD – Magister Inovasi Regional
- **Tujuan penggunaan:** Kode digunakan untuk mendukung kepentingan jurnal **“HoreAI: An Adaptive Satellite–Geoelectrical Framework for Predicting Recurrent Peatland Fire Locations in South Sumatra”**, khususnya **Phase 1: Calibrated Prediction and ERT Survey Targeting**.

## Fitur

- Membaca format `.dat` RES2DINV untuk Wenner, Wenner–Schlumberger, dipol–dipol, dan array umum.
- Menghitung faktor geometri dan konfigurasi elektroda.
- Membentuk mesh model dua dimensi.
- Menghitung Jacobian dengan pendekatan half-space homogen.
- Menjalankan inversi log-resistivitas dengan Gauss-Newton/Occam dan opsi robust IRLS.
- Menghasilkan pseudosection, model inversi, kurva RMS, sensitivitas, dan interpretasi gambut.

## Persyaratan

- Python 3.10 atau lebih baru
- NumPy

## Instalasi

```bash
git clone <URL_REPOSITORY_INI>
cd ert_inv_horeai
python3 -m pip install numpy
```

## Penggunaan

```python
from file_ert_inv import invert, parse_dat

with open("data.dat", "r", encoding="utf-8") as file:
    text = file.read()

parsed = parse_dat(text)
hasil = invert(
    parsed["data"],
    parsed["spasi"],
    iters=6,
    lam0=0.3,
    robust=False,
)
```

Nama keluaran dan format detail dapat dilihat pada fungsi-fungsi yang tersedia dalam `file_ert_inv.py`.

## Konteks penggunaan

Implementasi ini merupakan pendekatan inversi cepat dengan Jacobian half-space yang tetap selama iterasi. Hasil cocok sebagai analisis awal atau uji kualitas, tetapi tidak menggantikan perangkat komersial atau pembanding fisika lengkap untuk kontras resistivitas ekstrem.

## Lisensi dan perlindungan

Kode dalam repository ini dilindungi hak cipta. Repository publik memudahkan kolaborasi dan pemeriksaan, tetapi tidak memberikan izin kepada siapa pun untuk menyalin, memodifikasi, mendistribusikan, atau memakai kode secara komersial. Lihat [LICENSE](LICENSE) untuk ketentuan lengkap.

> Perlindungan lisensi dan hak cipta tidak dapat sepenuhnya mencegah pencurian atau plagiasi. Praktik yang lebih aman meliputi repository private, akses berbasis peran, pembatasan distribusi release/binary, pencatatan kontribusi, penandatanganan NDA untuk mitra, dan pemeriksaan lisensi sebelum integrasi pihak ketiga.

## Kontribusi

Kontribusi hanya diterima melalui persetujuan tertulis pemilik repository. Pembuat kontribusi tetap bertanggung jawab memastikan bahwa kontribusi tidak melanggar hak cipta atau lisensi pihak lain.
