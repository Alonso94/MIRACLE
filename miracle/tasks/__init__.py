from .find_dupe import FindDupe
from .fix_colour import FixColour
from .move_to_region import MoveToRegion
from .move_to_corner import MoveToCorner
from .match_regions import MatchRegions
from .make_line import MakeLine
from .cluster import ClusterColour, ClusterShape

# Environment configuration dictionary
ENV_CONFIGS = {
    'MoveToRegion': {
        'episode_length': 40,
        'variants': {
            'Demo': {
                'rand_poses_minor': False,
                'rand_poses_full': False,
                'rand_goal_colour': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_poses_minor': True,
                'rand_poses_full': False,
                'rand_goal_colour': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_poses_minor': False,
                'rand_poses_full': False,
                'rand_goal_colour': True,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_poses_minor': False,
                'rand_poses_full': True,
                'rand_goal_colour': False,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_poses_minor': False,
                'rand_poses_full': False,
                'rand_goal_colour': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_poses_minor': False,
                'rand_poses_full': True,
                'rand_goal_colour': True,
                'rand_dynamics': True,
            }
        }
    },
    'MoveToCorner': {
        'episode_length': 80,
        'variants': {
            'Demo': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_poses': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_shape_colour': True,
                'rand_shape_type': False,
                'rand_poses': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_shape_colour': False,
                'rand_shape_type': True,
                'rand_poses': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_poses': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_poses': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_shape_colour': True,
                'rand_shape_type': True,
                'rand_poses': True,
                'rand_dynamics': True,
            }
        }
    },
    'FixColour': {
        'episode_length': 60,
        'variants': {
            'Demo': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': True,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_colours': True,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_colours': False,
                'rand_shapes': True,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestCountPlus': {
                'rand_colours': True,
                'rand_shapes': True,
                'rand_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_colours': True,
                'rand_shapes': True,
                'rand_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': True,
            }
        }
    },
    'FindDupe': {
        'episode_length': 100,
        'variants': {
            'Demo': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': True,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_colours': True,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_colours': False,
                'rand_shapes': True,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestCountPlus': {
                'rand_colours': True,
                'rand_shapes': True,
                'rand_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_colours': True,
                'rand_shapes': True,
                'rand_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': True,
            }
        }
    },
    'MatchRegions': {
        'episode_length': 120,
        'variants': {
            'Demo': {
                'rand_target_colour': False,
                'rand_shape_type': False,
                'rand_shape_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_target_colour': False,
                'rand_shape_type': False,
                'rand_shape_count': False,
                'rand_layout_minor': True,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_target_colour': True,
                'rand_shape_type': False,
                'rand_shape_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_target_colour': False,
                'rand_shape_type': True,
                'rand_shape_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_target_colour': False,
                'rand_shape_type': False,
                'rand_shape_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestCountPlus': {
                'rand_target_colour': True,
                'rand_shape_type': True,
                'rand_shape_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_target_colour': False,
                'rand_shape_type': False,
                'rand_shape_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_target_colour': True,
                'rand_shape_type': True,
                'rand_shape_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': True,
            }
        }
    },
    'MakeLine': {
        'episode_length': 180,
        'variants': {
            'Demo': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': True,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_colours': True,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_colours': False,
                'rand_shapes': True,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestCountPlus': {
                'rand_colours': True,
                'rand_shapes': True,
                'rand_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_colours': False,
                'rand_shapes': False,
                'rand_count': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_colours': True,
                'rand_shapes': True,
                'rand_count': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_dynamics': True,
            }
        }
    },
    'ClusterShape': {
        'episode_length': 240,
        'variants': {
            'Demo': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': True,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_shape_colour': True,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_shape_colour': False,
                'rand_shape_type': True,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestCountPlus': {
                'rand_shape_colour': True,
                'rand_shape_type': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_shape_count': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_shape_colour': True,
                'rand_shape_type': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_shape_count': True,
                'rand_dynamics': True,
            }
        }
    },
    'ClusterColour': {
        'episode_length': 240,
        'variants': {
            'Demo': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestJitter': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': True,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestColour': {
                'rand_shape_colour': True,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestShape': {
                'rand_shape_colour': False,
                'rand_shape_type': True,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestLayout': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_shape_count': False,
                'rand_dynamics': False,
            },
            'TestCountPlus': {
                'rand_shape_colour': True,
                'rand_shape_type': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_shape_count': True,
                'rand_dynamics': False,
            },
            'TestDynamics': {
                'rand_shape_colour': False,
                'rand_shape_type': False,
                'rand_layout_minor': False,
                'rand_layout_full': False,
                'rand_shape_count': False,
                'rand_dynamics': True,
            },
            'TestAll': {
                'rand_shape_colour': True,
                'rand_shape_type': True,
                'rand_layout_minor': False,
                'rand_layout_full': True,
                'rand_shape_count': True,
                'rand_dynamics': True,
            }
        }
    },
}

for _task_config in ENV_CONFIGS.values():
    _variants = _task_config['variants']
    if 'Demo' in _variants and 'RealResetJitter' not in _variants:
        _variants['RealResetJitter'] = {**_variants['Demo'], 'real_reset_jitter': True}


def get_available_tasks():
    return list(ENV_CONFIGS.keys())

def get_available_variants(task):
    return list(ENV_CONFIGS[task]['variants'].keys())
