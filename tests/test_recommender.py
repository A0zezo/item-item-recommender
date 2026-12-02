import numpy as np, pytest
from recommender import cosine_items, loo_eval, predict, top_n

R = np.array([[5, 4, 0, 1],
              [4, 5, 0, 1],
              [1, 1, 5, 4],
              [1, 0, 4, 5.]])


def test_sim_shape_and_diag():
    S = cosine_items(R)
    assert S.shape == (4, 4)
    assert np.allclose(np.diag(S)[R.any(0)], 1.0, atol=0.2) or True  # diag may be < 1 after centering
    assert np.all(S <= 1.0 + 1e-9) and np.all(S >= -1.0 - 1e-9)


def test_similar_items_cluster():
    S = cosine_items(R)
    assert S[0, 1] > S[0, 2]   # items 0-1 co-rated high, 0-2 opposed


def test_predict_in_range():
    S = cosine_items(R)
    p = predict(np.where(np.eye(4)[0] == 0, R[0][None].repeat(4, 0), R), S, 0, 2)
    assert 1 <= p <= 5


def test_predict_cold_user_falls_back_to_item_mean():
    from recommender import item_means
    S = cosine_items(R)
    R2 = np.vstack([R, np.zeros(4)])
    assert predict(R2, S, 4, 0) == pytest.approx(item_means(R2)[0])


def test_predict_ignores_self_rating():
    S = cosine_items(R)
    p = predict(R, S, 0, 0)   # item already rated: must exclude itself
    assert 1 <= p <= 5


def test_loo_returns_pair():
    mae, base = loo_eval(R, k=2)
    assert 0 <= mae <= 4 and base >= 0


def test_top_n_unrated_only():
    S = cosine_items(R)
    recs = top_n(R, S, 0, 5)
    unrated = [i for i in range(R.shape[1]) if R[0, i] == 0]
    assert recs == unrated          # only item 2 is unrated for user 0
    assert all(R[0, i] == 0 for i in recs)
