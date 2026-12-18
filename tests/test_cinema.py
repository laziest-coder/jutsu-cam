import numpy as np
import pytest

from jutsu_cam.effects.base import Shot
from jutsu_cam.effects.cinema import BAR, SECONDS, AbsoluteCinema
from tests.test_smoke import person


def colorful(shape=(1080, 1920)):
    picture = np.full((*shape, 3), (60, 120, 200), np.uint8)
    picture[:, shape[1] // 2 :] = (180, 90, 40)
    return picture


def shot(live, mask=None):
    return Shot(live, None, lambda frame: np.zeros(frame.shape[:2], np.float32) if mask is None else mask)


def colorfulness(picture):
    return np.ptp(picture.astype(int), axis=2).mean()


def test_turns_black_and_white_with_bars_and_a_caption():
    effect, live = AbsoluteCinema(seed=0), colorful()
    effect.trigger(shot(live, person()), 0.0)
    before_caption, with_caption = effect.render(shot(live), 0.65), effect.render(shot(live), 3.0)
    assert colorfulness(with_caption) < 1
    bar = round(BAR * 1080)
    assert with_caption[: bar - 1].max() == 0 and with_caption[-bar + 1 :].max() == 0
    caption = np.s_[820:970, 400:1520]
    assert (with_caption[caption] > 240).mean() > (before_caption[caption] > 240).mean() + 0.03


def test_starts_and_ends_on_the_plain_picture():
    effect, live = AbsoluteCinema(seed=0), colorful()
    effect.trigger(shot(live), 0.0)
    assert np.abs(effect.render(shot(live), 0.0).astype(int) - live).max() <= 1
    assert effect.active and effect.busy
    assert effect.render(shot(live), SECONDS) is live
    assert not effect.active


def test_picture_stays_live_and_is_not_modified():
    effect, live = AbsoluteCinema(seed=0), colorful()
    effect.trigger(shot(live), 0.0)
    bright = effect.render(shot(np.full_like(live, 230)), 2.0)[300:700, 600:1300].mean()
    dark = effect.render(shot(np.full_like(live, 20)), 2.0)[300:700, 600:1300].mean()
    assert bright - dark > 150
    assert (live == colorful()).all()


@pytest.mark.parametrize("shape", [(720, 1280), (1328, 1760), (487, 861)])
def test_caption_fits_any_size(shape):
    effect, live = AbsoluteCinema(seed=0), colorful(shape)
    effect.trigger(shot(live), 0.0)
    assert effect.render(shot(live), 2.0).shape == live.shape
