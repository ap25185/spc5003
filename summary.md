# Summary of results

All four models were trained on synthetic data and evaluated on a held-out test set (20% of the data) that was never used for training.

## 1. Linear regression – points per game

![Cost curve](figures/linear_cost.png)

- **Data:** Each row is a player which features minutes played, shots attempted and free throw % and the target is points per game.
- **Convergence:** The cost flattens after around 40 epochs and the training and validation curves stay together so theres no overfitting.
- **Test results:** R² = 0.889, RMSE = 1.93 points, test MSE 3.72 vs noise variance 4
- **Recovered formula:** The learned weights match NumPy's exact solution and are close to the true values.
- **Suitability and limitations:** Linear regression suits this data because it was made from a linear formula. In real data, minutes and attempts would be correlated and effects might not be linear.

## 2. Logistic regression – shot made or missed

![Decision boundary](figures/logistic_boundary.png)

- **Data:** Each row is a shot, the features are shot distance and distance to the nearest defender and the target made is 1 or missed 0 are drawn randomly from a sigmoid probability.
- **Convergence:** Flat after around 50 epochs and validation cost is slightly higher than training but the gap doesnt grow.
- **Test results:** accuracy 80.0% (best possible 79.4%), made-shot precision 0.853, recall 0.818
- **Interpretation:** The decision boundary is a straight line which matches the true formula. Accuracy is the best possible so the remaining errors are random.
- **Limitations:** Real shooting has a non linear effect like the three point line and the shooter's skill themselves.

## 3. MLP – court zones

![Predicted zones](figures/mlp_regions.png)

- **Data:** Each row is a shot's position on a half court, the target is the zone, paint, mid range or three with little measurement noise.
- **Convergence:** Convergence goes flat after about 60 epochs and there are small wiggles from batches, training and validation curves overlap.
- **Test results:** MLP 95.0% vs linear baseline 61.7%
- **Interpretation:** The baseline can only draw straight lines and never predicts paint, while the MLP hidden layers learn the paint rectangle and the curved three point arc. Most errors are shots right on a zone line.
- **Limitations:** Shots were spread evenly so the paint has only 18% of the data whereas real shots are mostly near the basket and the arc.    

## 4. CNN – shapes

![Confusion matrix](figures/cnn_confusion.png)

- **Data:** Each example is a noisy 28x28 images each with a circle, square or triangle outline at a random size and position. 
- **Convergence:** Flat after about 14 epochs with slight overfitting 100% training vs 95% validation but the validation cost isnt rising
- **Test results:** CNN 96.7% (26,467 parameters) vs MLP 39.3% (54,595 parameters)
- **Interpretation:** Weight sharing lets the CNN learn edges and corners once and find them anywhere, whereas the MLP memorises pixel positions. Squares are the easiest one to recall 1 and the shapes with the most errors are small circles and triangles.
- **Limitations / improvements:** More training images, data augmentation and higher resolution will improve this model

## Overall

Linear and logistic regression are enough when the relationship is linear and they also reached the noise limit here. When the boundary is curved MLP is needed since 95% is much better than 62%. For images a CNN is far better than an MLP since 97% > 39% with less parameters because it shares weights across positions.