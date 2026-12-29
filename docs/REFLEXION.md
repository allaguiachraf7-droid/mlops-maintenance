# Reflection on the runs

I tried 3 models to predict machine failures and compared them in MLflow.

First I tried logistic regression. It finds many failures (recall 0.82),
but the precision is only 0.14, so most of its alarms are wrong.

Random forest was better (F1 0.61), but about half of its alarms
were still false.

Gradient boosting gave me the best result: F1 0.83 and precision 0.94.
That is why I chose it as the champion.

What I learned: looking at only one metric can be misleading. The model
with the best recall was actually the weakest one overall.

What is not perfect: it still misses about 1 failure in 4, the data is
synthetic, and I picked the model using the test set, so the score may
be a bit optimistic. A validation set would be better.
