# Results

While running the model, we observed that the naive bayes model gives us a better recommendations than the support vector machines for smaller number of tweets as more data is required to be given to a support vector machine to fully it. The support vector machine outperforms the naive bayes at when the dataset is higher. This similar logic can be applied while training the deep neural network. The deep neural network requires a massive amount of data before it can be trained efficiently, but once trained it performs very well.

The results achieved in the project are above satisfactory, as all the models work well with each other, and the architecture of the overall machine learning model is complex but enables us to give results in real time, i.e., it helps us identify the events that are happening around the world in real time. The accuracy achieved by each model is quite satisfactory, as we are trying to classify over 5000 hashtags. If we were to randomly pick one hashtag, the probability of picking a correct recommendation would be 1/5000 = 0.0002, or 0.02\%. But we are achieving an accuracy in the high 70s with the neural network. Similarly, we are able to achieve accuracies of 40\% with the naive bayes model for about 50 classes, and about 50\% for over 200 classes with the support vector machine.

# Conclusion

Three models combined and executing in parallel gives us better recommendations on the hashtags that could be used, as it recommends both newer and older hashtags. The buffering system is threaded, which takes care of the speed too. We need not wait indefinitely for a process to complete and waste time. This method takes into account its actual implementation in the real world.
This approach on building a recommender system to show users the possible hashtags that may be appropriate for the content of the tweet is highly time efficient. It can be used in the long run to give trending tweets providing social media admins an effective way to learn about trending hashtags that they could use with respect to their field, or in general, the current happenings about the world. Although this may be a very efficient method to give out recommendations, it could tend to be computationally very expensive, and must be run on a separate server, but it is definitely feasible in the real world.



