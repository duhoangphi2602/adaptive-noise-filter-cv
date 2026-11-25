import numpy as np

from noise_filter_cv.classifier.detector import NoiseClassifier, NoiseType


def _make_clean_gradient(h: int = 128, w: int = 128) -> np.ndarray:
    y = np.linspace(40, 200, h, dtype=np.float32)[:, None]
    x = np.linspace(0, 30, w, dtype=np.float32)[None, :]
    img = np.clip(y + x, 0, 255).astype(np.uint8)
    return img


def test_classifier_clean_image() -> None:
    clf = NoiseClassifier()
    img = _make_clean_gradient()
    report = clf.detect(img)
    assert report.is_clean is True
    assert report.labels == [NoiseType.CLEAN]
    assert report.sigma_estimate < clf.min_sigma


def test_classifier_salt_pepper() -> None:
    rng = np.random.default_rng(42)
    img = _make_clean_gradient()
    noisy = img.copy()
    mask = rng.random(img.shape)
    noisy[mask < 0.03] = 0
    noisy[mask > 0.97] = 255

    clf = NoiseClassifier()
    report = clf.detect(noisy)
    assert NoiseType.SALT_PEPPER in report.labels
    assert report.salt_pepper_ratio >= clf.min_noise_ratio


def test_classifier_gaussian_and_mixed() -> None:
    rng = np.random.default_rng(123)
    img = _make_clean_gradient().astype(np.float32)

    # Pure Gaussian (sigma=20)
    g_noisy = np.clip(img + rng.normal(0.0, 20.0, img.shape), 0, 255).astype(np.uint8)
    clf = NoiseClassifier()
    g_report = clf.detect(g_noisy)
    assert NoiseType.GAUSSIAN in g_report.labels
    assert 12.0 <= g_report.sigma_estimate <= 30.0

    # Mixed (S&P + Gaussian)
    mixed = g_noisy.copy()
    sp_mask = rng.random(img.shape)
    mixed[sp_mask < 0.03] = 0
    mixed[sp_mask > 0.97] = 255
    m_report = clf.detect(mixed)
    assert NoiseType.SALT_PEPPER in m_report.labels
    assert NoiseType.GAUSSIAN in m_report.labels
    assert NoiseType.MIXED in m_report.labels


def test_classifier_edge_cases_constant_and_singleton_channel() -> None:
    clf = NoiseClassifier()
    zeros = np.zeros((64, 64), dtype=np.uint8)
    all_255 = np.full((64, 64, 1), 255, dtype=np.uint8)

    r0 = clf.detect(zeros)
    r255 = clf.detect(all_255)
    assert r0.is_clean is True
    assert r0.sigma_estimate == 0.0
    assert r255.is_clean is True
    assert r255.sigma_estimate == 0.0
