"""Available effects, by the name used with --effect. The first one listed for a gesture is the default."""

from jutsu_cam.effects.base import Effect
from jutsu_cam.effects.cinema import AbsoluteCinema
from jutsu_cam.effects.crows import Crows
from jutsu_cam.effects.smoke import SmokePoof
from jutsu_cam.effects.snap import ThanosSnap
from jutsu_cam.effects.substitution import Substitution

# The order is also the order of the number keys.
EFFECTS: dict[str, type[Effect]] = {
    effect.name: effect for effect in (Substitution, SmokePoof, ThanosSnap, Crows, AbsoluteCinema)
}
