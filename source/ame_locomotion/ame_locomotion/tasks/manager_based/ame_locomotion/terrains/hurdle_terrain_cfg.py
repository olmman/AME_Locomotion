"""Terrain configuration for the AME G1 hurdle-specialized task."""

from isaaclab.terrains.terrain_generator_cfg import TerrainGeneratorCfg

import ame_locomotion.tasks.manager_based.ame_locomotion.terrains as terrain_gen


HURDLE_TERRAINS_CFG = TerrainGeneratorCfg(
    size=(8.0, 8.0),
    border_width=50.0,
    num_rows=7,
    num_cols=8,
    horizontal_scale=0.05,
    vertical_scale=0.005,
    slope_threshold=0.75,
    use_cache=False,
    sub_terrains={
        "flat_to_light_rough": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="flat",
            roughness=0.02,
        ),
        "single_hurdle": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="single",
            roughness=0.0,
        ),
        "single_hurdle_light_rough": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="single",
            roughness=0.02,
        ),
        "progressive_hurdles": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="progressive",
            roughness=0.0,
        ),
        "progressive_hurdles_light_rough": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="progressive",
            roughness=0.02,
        ),
        "three_hurdles_exact": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="exact",
            roughness=0.0,
        ),
        "three_hurdles_exact_light_rough": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="exact",
            roughness=0.02,
        ),
        "three_hurdles_randomized": terrain_gen.MeshHurdlesTerrainCfg(
            proportion=1.0,
            mode="randomized",
            roughness=0.02,
        ),
    },
)
"""Hurdle-specialized terrain configuration."""
