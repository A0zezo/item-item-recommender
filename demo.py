import numpy as np
from recommender import cosine_items, loo_eval, top_n

rng = np.random.default_rng(0)
# 60 users, 25 items, 5 taste factors: a rating is 5 if user and item share a factor, else 1 (+noise)
U, I, F = 150, 30, 5
P = rng.random((U, F)) < 0.4
Q = rng.random((I, F)) < 0.4
full = np.where((P @ Q.T) > 0, 5.0, 1.0)
mask = rng.random((U, I)) < 0.4
R = np.where(mask, np.round(np.clip(full + rng.normal(0, 0.4, (U, I)), 1, 5)), 0)
print(f"users {U}, items {I}, ratings {int((R>0).sum())} ({(R>0).mean()*100:.0f}% dense)")
for k in (5, 10, 20):
    mae, base = loo_eval(R, k)
    print(f"k={k:<3} leave-one-out MAE {mae:.3f}   global-mean baseline {base:.3f}")
S = cosine_items(R)
recs = [int(i) for i in top_n(R, S, 0, 5)]
print(f"user 0 top-5 recommendations (item ids): {recs}")
print(f"user 0 has already rated items: {np.where(R[0]>0)[0].tolist()}")
