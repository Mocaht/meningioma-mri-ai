# Beyin MR Ön İşleme ve Tümör Segmentasyonu

[🇬🇧 English](README.md)

Beyin MR görüntülerinde **4 adımlı ön işleme pipeline'ı** ve **MONAI Attention U-Net** tabanlı tümör segmentasyonu.

> Araştırma ve eğitim amaçlıdır. Klinik kullanım için değildir. Bu repoda **hasta verisi ve model ağırlığı bulunmaz**.

## Genel bakış

```
DICOM veya NIfTI  →  Ön işleme  →  Attention U-Net  →  Segmentasyon maskesi (.nii.gz)
```

### Ön işleme (`preprocessing.py`)

Eğitimde kullanılan Colab pipeline'ının inference uyarlaması:

| Adım | İşlem |
|------|--------|
| 1 | DICOM → NIfTI (SimpleITK) |
| 2 | 1 mm izotropik resample + merkezi crop/pad → 240×240×155 |
| 3 | T1ce / T2-FLAIR / T2 → T1 rigid kayıt, ardından SRI24 atlas kaydı (ANTs) |
| 4 | antspynet ile skull stripping |

Çıktı BraTS isimlendirmesiyle yazılır: `{case_id}-t1c.nii.gz`, `-t1n`, `-t2f`, `-t2w`.

NIfTI girdi verilirse ön işleme atlanır (dosyalar doğrudan modele gider).

### Segmentasyon modeli (`brats_model.py`)

- **Mimari:** MONAI `AttentionUnet` (2D slice-wise, çoklu modalite)
- **Girdi:** 4 modalite × 5 context slice = **20 kanal**
- **Çıktı:** 4 sınıf (arka plan + NCR + ED + ET)
- **Inference:** Batch slice inference, küçük bileşen filtreleme, hacim hesabı (mm³ / cm³)

## Kurulum

```powershell
cd meningioma-mri-ai
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**Not:** `antspynet` / `tensorflow` ilk çalıştırmada SRI24 şablonu ve skull-strip ağırlıklarını indirir. CPU'da ön işleme hasta başına birkaç dakika sürebilir.

## Model ağırlığı

`.pth` dosyaları repoda **yer almaz** (GitHub boyut limiti). Eğittiğin checkpoint dosyasını proje köküne koy:

```
meningioma-mri-ai/
  best_epoch.pth          ← buraya
  preprocessing.py
  brats_model.py
  ...
```

İleride GitHub Releases veya Hugging Face üzerinden indirme linki eklenebilir.

## Kullanım

### Tam pipeline (ön işleme + segmentasyon)

```powershell
python run_pipeline.py C:\path\to\dicom_folder --checkpoint best_epoch.pth
```

### Sadece ön işleme (Python)

```python
from preprocessing import run_preprocessing

result = run_preprocessing(
    raw_dir="path/to/dicom",
    out_dir="./preprocessed/case001",
    case_id="case001",
)
print(result["folder"])   # BraTS isimli NIfTI dosyalarının bulunduğu klasör
```

### Sadece segmentasyon (ön işlenmiş BraTS NIfTI ile)

```python
from brats_model import run_inference

result = run_inference(
    folder_path="./preprocessed/case001",
    checkpoint_path="best_epoch.pth",
    output_dir="./segmentation",
)
print(result["output_path"])
print(result["volumes"])
```

## Proje yapısı

```
meningioma-mri-ai/
├── preprocessing.py      # 4 adımlı DICOM/NIfTI ön işleme
├── brats_model.py        # Attention U-Net tanımı + inference
├── run_pipeline.py       # Örnek CLI
├── requirements.txt
├── .gitignore
├── README.md             # İngilizce
└── README.tr.md          # Türkçe (bu dosya)
```

## Bağımlılıklar

| Paket | Rol |
|-------|-----|
| MONAI + PyTorch | Attention U-Net, transform'lar |
| SimpleITK, nibabel, pydicom | Tıbbi görüntü okuma/yazma |
| ANTsPy, antspynet | Kayıt (registration) ve skull stripping |

## GitHub'a yükleme

```powershell
cd meningioma-mri-ai
git init
git add .
git commit -m "Add MRI preprocessing pipeline and Attention U-Net segmentation"
git branch -M main
git remote add origin https://github.com/KULLANICI_ADIN/meningioma-mri-ai.git
git push -u origin main
```

Önce GitHub'da **boş bir repo** oluştur (README ile başlatma).

## Sorumluluk reddi

Bu yazılım tıbbi cihaz değildir. Tanı veya tedavi kararı için kullanılmamalıdır. Gerçek hasta verisi bu repoya eklenmemelidir.

## Lisans

Kod sahibi: [Adını ekle]. Kullanım koşullarını belirlemek için bir `LICENSE` dosyası eklemen önerilir (ör. MIT).
