# preprocessing.py
#
# Colab'de modellerin egitiminde kullanilan 4 adimli on isleme pipeline'inin
# tek-hasta (inference) icin uyarlanmis halidir. Adim sirasi Colab'deki
# run_patient ile AYNI tutulmustur: step1 -> step3 -> step2 -> step4.
#
#   step1: DICOM -> NIfTI (SimpleITK)
#   step3: 1mm izotropik resample + merkezi crop / zero-pad -> (240,240,155)
#   step2: T1ce/T2FLAIR/T2 -> T1 rigid, ardindan T1 -> SRI24 atlasi (ANTs)
#   step4: antspynet CNN skull stripping
#
# Cikti, mevcut modellerin (classifier_model / brats_model) tanidigi BraTS
# isimlendirmesiyle (-t1c / -t1n / -t2f / -t2w) yazilir.

import os
import shutil
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import SimpleITK as sitk

# ANTs ve antspynet agir bagimliliklardir; sadece gerektiginde import edilir
# (modulun import edilmesi tensorflow'u erkenden yuklemesin diye).

# =============================================================================
#  YAPILANDIRMA
# =============================================================================

VOXEL_SIZE = 1.0                    # mm - izotropik voxel boyutu
TARGET_SHAPE = (240, 240, 155)      # BraTS standardi: W x H x D (voksel)
SS_THRESHOLD = 0.5                  # skull-strip olasilik esigi
SRI24_TEMPLATE = None               # None -> otomatik indir

# DICOM SeriesNumber -> modalite klasor adi (DEMO: tek cihaz/protokole ozgu).
# Farkli bir kaynaktan veri gelirse bu eslemeyi guncellemek gerekir.
SERIES_MAP = {2: "T2FLAIR", 3: "T2", 4: "T1", 13: "T1ce"}

# Pipeline ic anahtarlari -> gruplanmis DICOM klasor adlari
MODALITY_MAP = {
    "t1":    "T1",
    "t1gd":  "T1ce",
    "flair": "T2FLAIR",
    "t2":    "T2",
}

# Pipeline ic anahtarlari -> modellerin bekledigi BraTS modalite kodlari
BRATS_NAME_MAP = {
    "t1gd":  "t1c",   # kontrastli T1
    "t1":    "t1n",   # native T1
    "flair": "t2f",   # T2-FLAIR
    "t2":    "t2w",   # T2
}

# antspynet / SRI24 indirmeleri icin yerel cache klasoru
CACHE_DIR = Path(os.environ.get("MENENJIOM_TPL_CACHE",
                                str(Path(__file__).parent / "tpl_cache")))

# =============================================================================
#  LOG YARDIMCILARI
# =============================================================================

def _make_logger(log_fn):
    base = log_fn or (lambda m: print(m))

    def info(msg, *args):
        base("  i  " + (msg % args if args else msg))

    def warn(msg, *args):
        base("  !  " + (msg % args if args else msg))

    def err(msg, *args):
        base("  x  " + (msg % args if args else msg))

    def ok(msg, *args):
        base("  + " + (msg % args if args else msg))

    return info, warn, err, ok

# =============================================================================
#  GIRDI TESPITI VE MODALITE AYIRMA
# =============================================================================

def _list_nifti_files(folder: Path) -> List[Path]:
    skip = {"_preprocessed", "_converted_nifti", "segmentation_output", "_grouped_dicom"}
    return sorted(
        p for p in (list(folder.rglob("*.nii.gz")) + list(folder.rglob("*.nii")))
        if not any(s in p.parts for s in skip)
    )


def _nifti_modality_key(filename: str) -> Optional[str]:
    """Dosya adindan pipeline modalite anahtarini (t1/t1gd/flair/t2) tahmin eder.

    Kontrol sirasi onemlidir: t1ce/t1c ve flair, t1/t2'den ONCE bakilir."""
    name = filename.lower()
    if any(k in name for k in ("t1ce", "t1c", "t1gd", "t1-ce", "_ce", "gd")):
        return "t1gd"
    if "flair" in name or "t2f" in name or "t2-flair" in name:
        return "flair"
    if "t2w" in name or ("t2" in name and "t1" not in name):
        return "t2"
    if "t1n" in name or "t1" in name:
        return "t1"
    return None


def find_nifti_modalities(raw_dir: Path, log=None) -> Dict[str, Path]:
    """Hazir NIfTI yuklemelerinde dosya adindan 4 modaliteyi esler."""
    info, warn, _err, _ok = _make_logger(log)
    result: Dict[str, Path] = {}
    for f in _list_nifti_files(raw_dir):
        key = _nifti_modality_key(f.name)
        if key and key not in result:
            result[key] = f
            info("NIfTI modalite: %s -> %s", key, f.name)
    return result


def _classify_modality(ds) -> Optional[str]:
    """Bir DICOM serisini MR fizik etiketlerinden modaliteye siniflar.

    Donus: 't1' | 't1gd' | 'flair' | 't2' | None.
    SeriesNumber'a guvenmez; cihaz/protokol degisse de calisir.
    Kural ozeti:
      - Kontrast ajani verilmis + kisa TE  -> kontrastli T1 (t1gd)
      - Inversion-recovery + cok uzun TR/TI -> FLAIR
      - Uzun TR + uzun TE                   -> T2
      - Kisa TR + kisa TE                   -> T1
    """
    def _f(v):
        try:
            return float(v)
        except (TypeError, ValueError):
            return None

    seq = getattr(ds, "ScanningSequence", "")
    if isinstance(seq, (list, tuple)) or "MultiValue" in type(seq).__name__:
        seq = " ".join(str(s) for s in seq)
    seq = str(seq).upper()
    is_ir = "IR" in seq

    contrast = str(getattr(ds, "ContrastBolusAgent", "") or "").strip()
    tr = _f(getattr(ds, "RepetitionTime", None))
    te = _f(getattr(ds, "EchoTime", None))
    ti = _f(getattr(ds, "InversionTime", None))

    # 1) Kontrast verilmis + kisa TE -> kontrastli T1 (T1ce)
    if contrast and (te is None or te < 30):
        return "t1gd"
    # 2) FLAIR: inversion recovery + cok uzun TR (ya da uzun TI)
    if is_ir and ((tr is not None and tr >= 5000) or (ti is not None and ti >= 1800)):
        return "flair"
    # 3) T2: uzun TR + uzun TE
    if tr is not None and te is not None and tr >= 2000 and te >= 80:
        return "t2"
    # 4) T1: kisa TR + kisa TE
    if tr is not None and te is not None and tr < 1000 and te < 30:
        return "t1"
    # 5) Kaba geri dusus
    if te is not None and te >= 80:
        return "t2"
    if tr is not None and tr < 1000:
        return "t1"
    return None


def group_dicom_by_series(raw_dir: Path, work_dir: Path, log=None) -> Dict[str, Path]:
    """DICOM dosyalarini once SeriesNumber'a gore toplar, sonra her seriyi MR
    fizik etiketlerinden (TR/TE/TI/kontrast) modaliteye siniflar.

    SeriesNumber cihazdan cihaza degisebildigi icin sabit eslemeye guvenilmez;
    sadece fizik etiketleri sonuc vermezse SERIES_MAP'e geri dusulur.
    Donen sozluk: pipeline anahtari (t1/t1gd/flair/t2) -> gruplanmis klasor yolu."""
    import pydicom
    from collections import defaultdict

    info, warn, _err, ok = _make_logger(log)
    if work_dir.exists():
        shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    # 1) Tum (uzantisiz dahil) DICOM dosyalarini SeriesNumber'a gore topla
    series_files: Dict[int, list] = defaultdict(list)
    series_rep: Dict[int, object] = {}
    for root, _dirs, files in os.walk(str(raw_dir)):
        for fname in files:
            if fname.upper() == "DICOMDIR":
                continue
            fpath = os.path.join(root, fname)
            try:
                ds = pydicom.dcmread(fpath, stop_before_pixels=True, force=True)
                series_no = int(ds.SeriesNumber)
            except Exception:
                continue
            series_files[series_no].append((fpath, ds))
            series_rep.setdefault(series_no, ds)

    if not series_files:
        return {}

    # 2) Her seriyi modaliteye sinifla (once fizik etiketleri, sonra SERIES_MAP)
    folder_to_key = {v: k for k, v in MODALITY_MAP.items()}
    series_key: Dict[int, Optional[str]] = {}
    for sn, ds in series_rep.items():
        key = _classify_modality(ds)
        if key is None:
            folder = SERIES_MAP.get(sn)
            key = folder_to_key.get(folder) if folder else None
        series_key[sn] = key
        info("Seri %d (%d dilim) -> %s", sn, len(series_files[sn]), key or "?")

    # 3) Ayni anahtara birden cok seri dustuyse dilim sayisi fazla olan kazanir
    assigned: Dict[str, int] = {}
    for sn in sorted(series_files, key=lambda s: -len(series_files[s])):
        key = series_key.get(sn)
        if key and key not in assigned:
            assigned[key] = sn

    # 4) Atanan serileri modalite klasorlerine kopyala
    result: Dict[str, Path] = {}
    n_copied = 0
    for key, sn in assigned.items():
        dest_dir = work_dir / key
        dest_dir.mkdir(parents=True, exist_ok=True)
        for i, (fpath, ds) in enumerate(series_files[sn]):
            try:
                inst = int(ds.InstanceNumber)
            except Exception:
                inst = i
            shutil.copy2(fpath, dest_dir / f"{key}_{inst:04d}.dcm")
            n_copied += 1
        result[key] = dest_dir
        ok("Modalite atandi: %s <- Seri %d (%d dilim)", key, sn, len(series_files[sn]))

    ok("DICOM gruplama tamamlandi: %d modalite, %d dosya", len(result), n_copied)
    return result

# =============================================================================
#  STEP 1 - DICOM -> NIfTI
# =============================================================================

def step1_dicom_to_nifti(dicom_dir: Path, output_dir: Path,
                         subject_id: str, modality: str, log=None) -> Path:
    info, _warn, _err, ok = _make_logger(log)
    output_dir.mkdir(parents=True, exist_ok=True)
    out_path = output_dir / f"{subject_id}_{modality}_raw.nii.gz"

    series_ids = sitk.ImageSeriesReader.GetGDCMSeriesIDs(str(dicom_dir))
    if series_ids:
        file_names = sitk.ImageSeriesReader.GetGDCMSeriesFileNames(
            str(dicom_dir), series_ids[0]
        )
    else:
        file_names = sorted([
            str(f) for f in dicom_dir.iterdir()
            if f.is_file() and (f.suffix.lower() == ".dcm" or f.suffix == "")
        ])

    if not file_names:
        raise FileNotFoundError(f"DICOM dosyasi bulunamadi: {dicom_dir}")

    info("%s | %s -> %d dosya okunuyor...", subject_id, modality, len(file_names))

    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(file_names)
    reader.MetaDataDictionaryArrayUpdateOn()
    reader.LoadPrivateTagsOn()
    image = reader.Execute()

    image = sitk.DICOMOrient(image, "RAS")
    sitk.WriteImage(image, str(out_path))

    sz = image.GetSize()
    sp = image.GetSpacing()
    ok("%s | %s -> boyut: %s spacing: (%.2f, %.2f, %.2f) mm",
       subject_id, modality, sz, sp[0], sp[1], sp[2])
    return out_path

# =============================================================================
#  STEP 3 - 1mm RESAMPLE + CROP/PAD
# =============================================================================

def _crop_or_pad(image: sitk.Image, target: tuple) -> sitk.Image:
    """Goruntuyu hedef boyuta (W, H, D) getirir: fazlasi merkezden kirpilir,
    eksigi simetrik sifir-doldurma ile tamamlanir."""
    current = image.GetSize()
    bg = float(sitk.GetArrayFromImage(image).min())

    lower_crop, upper_crop = [], []
    lower_pad, upper_pad = [], []

    for cur, tgt in zip(current, target):
        if cur > tgt:
            diff = cur - tgt
            lc = diff // 2
            lower_crop.append(lc)
            upper_crop.append(diff - lc)
            lower_pad.append(0); upper_pad.append(0)
        elif cur < tgt:
            diff = tgt - cur
            lp = diff // 2
            lower_crop.append(0); upper_crop.append(0)
            lower_pad.append(lp)
            upper_pad.append(diff - lp)
        else:
            lower_crop.append(0); upper_crop.append(0)
            lower_pad.append(0); upper_pad.append(0)

    if any(v > 0 for v in lower_crop + upper_crop):
        image = sitk.Crop(image, lower_crop, upper_crop)
    if any(v > 0 for v in lower_pad + upper_pad):
        image = sitk.ConstantPad(image, lower_pad, upper_pad, bg)
    return image


def step3_resample(nifti_paths: Dict[str, Path], output_dir: Path, subject_id: str,
                   voxel_size: float = VOXEL_SIZE,
                   target_shape: tuple = TARGET_SHAPE, log=None) -> Dict[str, Path]:
    _info, _warn, _err, ok = _make_logger(log)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {}

    for mod, path in nifti_paths.items():
        img = sitk.ReadImage(str(path))
        orig_sp = img.GetSpacing()
        orig_sz = img.GetSize()
        new_sp = [voxel_size] * 3
        new_sz = [int(round(orig_sz[i] * orig_sp[i] / voxel_size)) for i in range(3)]

        rs = sitk.ResampleImageFilter()
        rs.SetOutputSpacing(new_sp)
        rs.SetSize(new_sz)
        rs.SetOutputDirection(img.GetDirection())
        rs.SetOutputOrigin(img.GetOrigin())
        rs.SetTransform(sitk.Transform())
        rs.SetDefaultPixelValue(float(sitk.GetArrayFromImage(img).min()))
        rs.SetInterpolator(sitk.sitkBSpline)
        resampled = rs.Execute(img)

        final = _crop_or_pad(resampled, target_shape)

        out = output_dir / f"{subject_id}_{mod}_1mm.nii.gz"
        sitk.WriteImage(final, str(out))
        result[mod] = out
        ok("%s | %s %s ->(resample)-> %s ->(crop/pad)-> %s",
           subject_id, mod, orig_sz, tuple(new_sz), final.GetSize())
    return result

# =============================================================================
#  STEP 2 - CO-REGISTRATION (SRI24)
# =============================================================================

def _get_sri24(template_path=None, log=None) -> Optional[Path]:
    """Kayit (co-registration) icin SRI24 atlasini dondurur; bulunamazsa None.

    NOT: MNI152'ye geri DUSULMEZ. Cunku MNI152 (182x218x182) modellerin
    bekledigi 240x240x155 boyutuna uymaz ve segmentasyon agini bozar. SRI24
    yoksa atlas kaydi atlanir ve goruntuler step3'un 240x240x155 uzayinda kalir.

    Oncelik:
      1) Acikca verilen template_path
      2) Yerel sablon (templates/ klasoru veya cache)
      3) antspynet'te gecerli bir SRI24 anahtari varsa indir
    """
    info, warn, _err, ok = _make_logger(log)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    # 1) Acikca verilen sablon
    if template_path and Path(template_path).exists():
        info("SRI24 sablonu (parametre) kullaniliyor: %s", template_path)
        return Path(template_path)

    # 2) Yerel sablon dosyalari
    local_candidates = [
        CACHE_DIR / "sri24T1.nii.gz",
        Path(__file__).parent / "templates" / "sri24T1.nii.gz",
        Path(__file__).parent / "templates" / "sri24.nii.gz",
    ]
    for c in local_candidates:
        if c.exists():
            info("SRI24 sablonu bulundu: %s", c)
            return c

    # 3) antspynet'te gecerli bir SRI24 anahtari varsa indir
    try:
        import antspynet
        valid = antspynet.get_antsxnet_data("show")
        for key in ("sri24", "sri24T1"):
            if key in valid:
                info("SRI24 indiriliyor (antspynet '%s')...", key)
                src = antspynet.get_antsxnet_data(key)
                cached = CACHE_DIR / "sri24T1.nii.gz"
                shutil.copy(src, cached)
                ok("SRI24 indirildi -> %s", cached)
                return cached
    except Exception as e:
        warn("antspynet SRI24 alinamadi: %s", e)

    warn("SRI24 sablonu bulunamadi; atlas kaydi ATLANIYOR ve goruntuler "
         "hastanin kendi 1mm / 240x240x155 uzayinda birakiliyor. Egitimle "
         "birebir hizalama icin SRI24 T1 sablonunu "
         "AI/ai/templates/sri24T1.nii.gz olarak ekleyin.")
    return None


def step2_coregister(nifti_paths: Dict[str, Path], output_dir: Path, subject_id: str,
                     template_path=None, log=None) -> Dict[str, Path]:
    import ants

    info, _warn, _err, ok = _make_logger(log)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {}

    if "t1" not in nifti_paths:
        raise ValueError("Co-registration icin T1 modalitesi zorunludur.")

    t1_ants = ants.image_read(str(nifti_paths["t1"]))
    result["t1"] = nifti_paths["t1"]

    # 2a: T1ce, T2FLAIR, T2 -> T1
    for mod, path in nifti_paths.items():
        if mod == "t1":
            continue
        info("%s | %s -> T1 rigid registration...", subject_id, mod)
        reg = ants.registration(
            fixed=t1_ants,
            moving=ants.image_read(str(path)),
            type_of_transform="Rigid",
            verbose=False,
        )
        p = output_dir / f"{subject_id}_{mod}_to_t1.nii.gz"
        ants.image_write(reg["warpedmovout"], str(p))
        result[mod] = p
        ok("%s | %s -> T1 hizalandi.", subject_id, mod)

    # 2b: T1 -> SRI24; digerleri ayni transform ile
    atlas_path = _get_sri24(template_path, log)
    if atlas_path is None:
        # SRI24 yok: atlas kaydi atlanir. 2a ile diger modaliteler zaten T1'e
        # hizalandi ve hepsi step3'un 240x240x155 izgarasinda. Boylece model
        # dogru boyutta girdi alir (yaklasik, atlas-normalize edilmemis).
        ok("%s | Atlas (SRI24) yok; atlas kaydi atlandi, 240x240x155 korunuyor.",
           subject_id)
        return result

    atlas = ants.image_read(str(atlas_path))
    info("%s | T1 -> SRI24 rigid registration...", subject_id)
    t1_reg = ants.registration(
        fixed=atlas,
        moving=t1_ants,
        type_of_transform="Rigid",
        verbose=False,
    )
    p = output_dir / f"{subject_id}_t1_sri24.nii.gz"
    ants.image_write(t1_reg["warpedmovout"], str(p))
    result["t1"] = p
    ok("%s | T1 -> SRI24 tamamlandi.", subject_id)

    for mod in ("t1gd", "flair", "t2"):
        if mod not in result:
            continue
        info("%s | %s -> SRI24 transform uygulaniyor...", subject_id, mod)
        warped = ants.apply_transforms(
            fixed=atlas,
            moving=ants.image_read(str(result[mod])),
            transformlist=t1_reg["fwdtransforms"],
            interpolator="linear",
        )
        p = output_dir / f"{subject_id}_{mod}_sri24.nii.gz"
        ants.image_write(warped, str(p))
        result[mod] = p
        ok("%s | %s -> SRI24 tamamlandi.", subject_id, mod)

    return result

# =============================================================================
#  GUVENLIK - HEDEF BOYUTA ZORLA (model uyumu)
# =============================================================================

def _enforce_target_shape(paths: Dict[str, Path], out_dir: Path, subject_id: str,
                          target_shape: tuple = TARGET_SHAPE, log=None) -> Dict[str, Path]:
    """Tum modaliteleri TARGET_SHAPE'e (240x240x155) getirir.

    Segmentasyon agi (2B AttentionUnet, 4 downsample) en-boy boyutlarinin 16'ya
    bolunmesini bekler. Atlas farkli boyuttaysa (ya da atlas kaydi atlandiysa)
    bu adim merkezi crop/pad ile boyutu garanti eder; zaten dogruysa dokunmaz."""
    _i, _w, _e, ok = _make_logger(log)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed: Dict[str, Path] = {}
    for mod, p in paths.items():
        img = sitk.ReadImage(str(p))
        if tuple(img.GetSize()) == tuple(target_shape):
            fixed[mod] = p
            continue
        img2 = _crop_or_pad(img, tuple(target_shape))
        out = out_dir / f"{subject_id}_{mod}_fixed.nii.gz"
        sitk.WriteImage(img2, str(out))
        fixed[mod] = out
        ok("%s | %s boyut %s -> %s (model uyumu icin crop/pad)",
           subject_id, mod, img.GetSize(), img2.GetSize())
    return fixed

# =============================================================================
#  STEP 4 - SKULL STRIPPING (antspynet)
# =============================================================================

def step4_skull_strip(nifti_paths: Dict[str, Path], output_dir: Path, subject_id: str,
                      threshold: float = SS_THRESHOLD, log=None) -> Dict[str, Path]:
    import ants
    import antspynet

    info, _warn, _err, ok = _make_logger(log)
    output_dir.mkdir(parents=True, exist_ok=True)
    result: Dict[str, Path] = {}

    if "t1" not in nifti_paths:
        raise ValueError("Skull stripping icin T1 modalitesi zorunludur.")

    info("%s | CNN beyin maskesi hesaplaniyor (GPU yoksa ~dakikalar)...", subject_id)
    t1_ants = ants.image_read(str(nifti_paths["t1"]))
    prob = antspynet.brain_extraction(t1_ants, modality="t1", verbose=False)

    brain_mask = t1_ants.new_image_like((prob.numpy() >= threshold).astype("float32"))
    mask_path = output_dir / f"{subject_id}_brain_mask.nii.gz"
    ants.image_write(brain_mask, str(mask_path))
    ok("%s | Maske kaydedildi: %s", subject_id, mask_path.name)

    for mod, path in nifti_paths.items():
        img = ants.image_read(str(path))
        bm = (
            ants.resample_image_to_target(brain_mask, img)
            if img.shape != brain_mask.shape else brain_mask
        )
        stripped = ants.mask_image(img, bm)
        out = output_dir / f"{subject_id}_{mod}_brain.nii.gz"
        ants.image_write(stripped, str(out))
        result[mod] = out
        ok("%s | %s skull-stripped -> %s", subject_id, mod, out.name)

    return result

# =============================================================================
#  ORKESTRASYON
# =============================================================================

def _fill_missing_modalities(paths: Dict[str, Path], log=None) -> Dict[str, Path]:
    """Eksik modaliteleri mevcut bir modaliteyle doldurur (model 4 kanal bekler).
    T1 zorunlu oldugundan yoksa hata verir."""
    _info, warn, _err, _ok = _make_logger(log)
    filled = dict(paths)
    if "t1" not in filled:
        if not filled:
            raise FileNotFoundError("Hicbir gecerli modalite bulunamadi.")
        # T1 yoksa pipeline (registration/skull-strip) calismaz; en azindan
        # mevcut ilk modaliteyi T1 olarak kullan (demo guvenligi).
        first = next(iter(filled.values()))
        filled["t1"] = first
        warn("T1 bulunamadi; mevcut modalite T1 yerine kullaniliyor.")
    for key in ("t1", "t1gd", "flair", "t2"):
        if key not in filled:
            filled[key] = filled["t1"]
            warn("Eksik modalite '%s' T1 ile dolduruldu.", key)
    return filled


def run_preprocessing(raw_dir, out_dir, case_id: str,
                      template_path=SRI24_TEMPLATE,
                      voxel_size: float = VOXEL_SIZE,
                      target_shape: tuple = TARGET_SHAPE,
                      ss_threshold: float = SS_THRESHOLD,
                      log=None) -> Dict[str, str]:
    """Tek bir hasta klasoru icin 4 adimli on islemeyi calistirir.

    Adim sirasi: step1 -> step3 -> step2 -> step4 (egitimle ayni).

    Donen sozluk modellerin tanidigi BraTS isimleriyle yazilmis 4 dosyanin
    bulundugu klasoru ve dosya yollarini icerir:
      {'folder': <on islenmis klasor>, 't1c': ..., 't1n': ...,
       't2f': ..., 't2w': ..., 'case_name': case_id}
    """
    info, warn, _err, ok = _make_logger(log)
    raw_dir = Path(raw_dir)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    work = out_dir / "_work"
    work.mkdir(parents=True, exist_ok=True)

    # --- Girdi tespiti ---
    # NIfTI yuklendiyse on isleme YAPILMAZ (dosyalar zaten islenmis kabul edilir);
    # sadece BraTS isimleriyle kopyalanip dogrudan modele verilir.
    # On isleme adimlari (DICOM->NIfTI, 1mm, SRI24, skull strip) yalnizca DICOM icin calisir.
    nifti_map = find_nifti_modalities(raw_dir, log)

    if nifti_map:
        info("Girdi tipi: NIfTI (%d modalite) -> ON ISLEME ATLANIYOR "
             "(dosyalar oldugu gibi kullanilacak).", len(nifti_map))
        nifti_map = _fill_missing_modalities(nifti_map, log)
        final: Dict[str, str] = {"folder": str(out_dir), "case_name": case_id}
        for key, brats in BRATS_NAME_MAP.items():
            src = nifti_map.get(key)
            if src is None:
                continue
            suffix = ".nii.gz" if str(src).lower().endswith(".nii.gz") else ".nii"
            dst = out_dir / f"{case_id}-{brats}{suffix}"
            if dst.exists():
                dst.unlink()
            shutil.copy2(str(src), str(dst))
            final[brats] = str(dst)
            ok("NIfTI (islenmeden) -> %s", dst.name)
        ok("NIfTI girdisi hazir, on isleme uygulanmadi -> %s", out_dir)
        return final

    info("Girdi tipi: DICOM -> 4 adimli on isleme calisacak.")
    grouped = group_dicom_by_series(raw_dir, work / "_grouped_dicom", log)
    if not grouped:
        raise FileNotFoundError(
            "Gecerli DICOM serisi bulunamadi (dosyalar okunamadi ya da modalite "
            "siniflanamadi). Klasorde 4 modaliteyi iceren DICOM dosyalari olmali."
        )
    # step1: her gruplanmis modalite klasorunu NIfTI'ye cevir
    step1_dir = work / "01_nifti"
    raw_paths = {}
    for key, dcm_dir in grouped.items():
        try:
            raw_paths[key] = step1_dicom_to_nifti(dcm_dir, step1_dir, case_id, key, log)
        except Exception as e:
            warn("step1 hata [%s]: %s", key, e)

    raw_paths = _fill_missing_modalities(raw_paths, log)

    # step3: 1mm resample + crop/pad
    step3_dir = work / "02_resampled"
    resampled = step3_resample(raw_paths, step3_dir, case_id, voxel_size, target_shape, log)

    # step2: co-registration -> SRI24 (yoksa 240x240x155 korunur)
    step2_dir = work / "03_registered"
    registered = step2_coregister(resampled, step2_dir, case_id, template_path, log)

    # GUVENLIK: modeller 240x240x155 bekler; atlas farkli boyut verdiyse zorla
    registered = _enforce_target_shape(registered, work / "03b_fixed", case_id,
                                       target_shape, log)

    # step4: skull stripping
    step4_dir = work / "04_skull_stripped"
    stripped = step4_skull_strip(registered, step4_dir, case_id, ss_threshold, log)

    # --- Cikti: modellerin tanidigi BraTS isimleriyle yaz ---
    final = {"folder": str(out_dir), "case_name": case_id}
    for key, brats in BRATS_NAME_MAP.items():
        src = stripped.get(key)
        if src is None:
            continue
        dst = out_dir / f"{case_id}-{brats}.nii.gz"
        if dst.exists():
            dst.unlink()
        shutil.copy2(str(src), str(dst))
        final[brats] = str(dst)
        ok("Cikti: %s -> %s", key, dst.name)

    ok("On isleme tamamlandi -> %s", out_dir)
    return final
