import numpy as np
from scipy import sparse

from recsys import coldstart


def test_top_neighbors_keeps_largest_per_row():
    sim = sparse.csr_matrix(np.array([[0, .9, .1, .5], [.9, 0, .2, 0], [0, 0, 0, 0], [.5, .3, .4, 0]]))
    top = coldstart.top_neighbors(sim, 2).toarray()
    assert np.allclose(top[0], [0, .9, 0, .5]) and np.allclose(top[3], [.5, 0, .4, 0])
    assert top[2].sum() == 0


def test_from_items_sums_excludes_and_fills():
    sim = sparse.csr_matrix(np.array([[0, .5, .4, 0, 0], [0, 0, .3, .2, 0],
                                      [0, 0, 0, 0, 0], [0, 0, 0, 0, 0], [0, 0, 0, 0, 0]]))
    fallback = np.array([4, 0, 3, 2, 1])
    # picked 0 and 1: item 2 = .4 + .3, item 1 is picked, item 3 = .2, then fallback fills (4)
    assert coldstart.from_items(sim, [0, 1], fallback, k=3) == [2, 3, 4]
    assert coldstart.from_items(sim, [], fallback, k=2) == [4, 0]
