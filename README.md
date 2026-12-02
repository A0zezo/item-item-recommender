# item-item-recommender

Item-item collaborative filtering: user-mean-centered cosine similarity between items, predictions as item mean plus similarity-weighted neighbor deviations, evaluated with leave-one-out against a global-mean baseline.

## Real output (python demo.py, synthetic 150 users x 30 items, 5 latent taste factors, 40% density)

```
users 150, items 30, ratings 1817 (40% dense)
k=5   leave-one-out MAE 1.165   global-mean baseline 1.887
k=10  leave-one-out MAE 1.202   global-mean baseline 1.887
k=20  leave-one-out MAE 1.213   global-mean baseline 1.887
user 0 top-5 recommendations (item ids): [11, 6, 5, 17, 15]
user 0 has already rated items: [3, 7, 8, 9, 13, 16, 19, 20, 21, 24, 25, 28]
```

## Notes on getting here

- Leave-one-out MAE beats the global-mean baseline by about 38% (1.165 vs 1.887 at k=5). Ratings are near-bimodal (1 or 5), so 1.16 is still a large absolute error: the model gets direction right but hedges toward the middle.
- Two implementation details matter, and both are tested: predictions must use item-mean deviations, not raw ratings (raw ratings with signed similarities barely beat the mean), and the target item's own rating must be excluded from its neighbor set.
- Estimated similarities correlate 0.88 with the true item correlations from the generating matrix at this density.

## Honest limits

- Synthetic ratings with clean factor structure; real rating matrices are noisier and sparser. At 25% density with 60 users (about 4 co-ratings per item pair) the similarity estimates were pure noise and the model lost to the baseline, which is why the demo uses a denser matrix.
- No cold-start handling beyond falling back to item/global means.

## Run

```
pip install -r requirements.txt
python demo.py
python -m pytest -q   # 7 tests
```
