import numpy as np
import enum

class ShapeType(str, enum.Enum):
    TRIANGLE = 'triangle'
    SQUARE = 'square'
    PENTAGON = 'pentagon'
    # hexagon is somewhat hard to distinguish from pentagon, and octagon is
    # very hard to distinguish from circle at low resolutions
    HEXAGON = 'hexagon'
    OCTAGON = 'octagon'
    CIRCLE = 'circle'
    STAR = 'star'

class ShapeColour(str, enum.Enum):
    RED = 'red'
    GREEN = 'green'
    BLUE = 'blue'
    YELLOW = 'yellow'

# limited set of types and colours to use for random generation
# (WARNING: not all benchmarks use the two arrays below! Some have used their
# own arrays so that changes to the base SHAPE_TYPES array don't break the
# benchmark's default shape layout.)
SHAPE_TYPES = np.asarray([
    ShapeType.SQUARE,
    ShapeType.PENTAGON,
    ShapeType.STAR,
    ShapeType.CIRCLE,
], dtype='object')
SHAPE_COLOURS = np.asarray([
    ShapeColour.RED,
    ShapeColour.GREEN,
    ShapeColour.BLUE,
    ShapeColour.YELLOW,
], dtype='object')