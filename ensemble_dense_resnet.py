"""
This ensemble model is expected to perform better than the individual models, 
as it combines the strengths of both DenseNet and ResNet architectures. 
The ensemble approach can help to reduce overfitting and improve generalization 
by leveraging the diversity of the two models. From the initial tests done using
these two models, we get remarkably good results, and we expect the ensemble to
perform even better. To train the model effectively, we are planning to train 
the individual pathologies separately, as this allows us to focus on the specific 
features relevant to each pathology. We are going to proceed by individually taking 
each pathology, training the model on it, and then combining the predictions from 
both models to get the final output. This approach should help us to achieve better
performance on each pathology, as we can tailor the training process to the specific 
characteristics of each condition. Overall, we are optimistic that this ensemble model 
will yield improved results compared to using either DenseNet or ResNet alone.
"""