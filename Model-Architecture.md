# Data Source

NLTK tweets are taken as our dataset. The NLTK dataset contains tweets of General Elections 2015, which are only used for training purposes because its specific to a particular topic. Since we aim to generate hashtags in real time, Tweepy, the Twitter's API is used for testing purposes. Tweets in their raw form becoming very difficult to analyze, and therefore they need to be preprocessed and then given to our models. The metadata of the tweet consists of many fields, like location, timestamp, user details, URLs mentioned in the tweet etc. However, all this is not required for our model. We are only concerned with the text of the tweet written by the user and no other details. Therefore, we take care that only the tweet, i.e., the text in the tweet is recorded in the dataset and nothing more, just to reduce the complexity.

# Preprocessing

Various techniques of Natural Language Processing have been used to preprocess the data for the contents in the tweet. Post using the word tokenizer and tweet tokenizer, a lot of changes are applied to the tweets in order to standardize them so that the models can easily classify to give an appropriate result. Contraction words like cant, dont, etc have been replaced by their original words like can not and do not respectively. The words are then lemmatized, aiming to remove inflectional endings and to return the base or dictionary form of a word. Next, stopwords are removed because they are not at all relevant and should not be taken into consideration while recommending hashtags. Any forms of URLs present in the tweet are also removed. Lastly, slang language, which mostly consists of abbreviated words, is replaced by complete, meaningful words. Another of the methods used in preprocessing, is correcting the misspelled words. Spelling corrector, made by Peter Norvig has been adopted for the same [] - an edit to a word is carried out by deletion, transposition (swapping), replacement or insertion. Words are restricted to a limited vocabulary defined for this method and the number of edits made to a misspelled word, to convert it into a meaningful word from the vocabulary is taken into account. Corrections that require two simple edits are also taken into consideration, generating a much bigger set of probabilities, but not necessary all words formed are known words. P(word) is estimated by its occurance in a text file containing a million words, big.txt. It is a concatenation of public domain book excerpts from Project Gutenberg and lists of most frequent words from Wiktionary and the British National Corpus. This model gives around 68-75\% accuracy. 
Additionally for the deep neural network, there is a requirement of converting the message into a vector. For this purpose, we used a one-hot encoded vector where each vector is the size of the number of words in the GloVe dictionary, where the position of `1' represented that the word, relative to the position in the GloVe dictionary, is present in the message. We chose the GloVe dictionary as there is a partial ordering of words, based on their semantics [].

# Naive Bayes Model
The input to the Naive Bayes classifier is a file containing a dictionary, wherein
the keys are the hashtags and the values are words of the corresponding cleaned tweet (stored in the form of a list).  Tweets that do not contain a hashtag in the
training set are omitted.
Naive Bayes Theorem states :
P(A|B) = P(B|A)P(A)/ P(B)
Where, 
1) P(A) represents the prior probability, or initial belief of A
2) P(A|B) represents the conditonal probability of A given B
3) P(B|A) / P(B) represents the support B provides for A
We are examining the following conditional probability :
P(hashtag/tweet) =P(hashtag)∗P(tweets/hashtags) / P(tweets)

The  algorithm  makes  a  naive  assumption  that  all  features  are  independent,
given the hashtag :
P(hashtag|tweets) =P(hashtag)∗P(t1|hashtag)∗...∗P(tn|hashtag)/ P(tweets)
Rather  than  computing  P(tweet)  explicitly,  the  algorithm  just  calculates  the
numerator for each label, and normalizes them so they sum to one :
P(hashtag|tweet)={P(hashtag)*P(t1|hashtag)*..P(tn|hashtag)} / {SUM[h](P(h)*P(t1|h)*..P(tn|h)}

If  the  classifier  encounters  an  input  with  a  feature  that  has  never  been  seen with any label, then rather than assigning a probability of 0 to all labels, it will ignore that feature.  Hence, all tweets having no hashtags, are ignored. Training is performed on the feature set and while testing, the most probable hashtag is returned.

# Support Vector Machine

The text is converted into vectors for SVM predictions.  Its implementation is somewhat similar to that of Naive-Bayes.  The input again, is taken in the form of a dictionary, where the keys are the hashtags and the values is a list containing the words of the corresponding cleaned tweet. While forming the dictionary from the tweets and their hashtags, if hashtag(s) is absent from a tweet, that tweet is ignored, for simplicity purposes.  SVM was trained by Linear as well as Radial Basis Functions(RBF). It turns out that Linear SVM gave an accuracy of 35%. On the contrary, RBF resulted into an accuracy of 13%.  Thus, Linear SVM is adapted for furthur computations.

# Combined Model

We know that a deep neural network takes a lot of time to train, and for every new hashtag, a new class is to be created, and all the tweets need to be trained yet again. This is not feasible computationally and is very time-consuming. There, we decided to use smaller classifiers to train for fewer tweets which can be trained repeated with very little cost of time. Our idea involves combining three models of classifiers and running them simultaneously. The classifiers are Naive Bayes, Support Vector Machines, and a Deep Neural Network. Each model has a buffer which indicates as to how many tweets it can train at a time. The buffers are set for all the three models : Naive Bayes - 100 tweets, Support Vector Machine - 1,000 tweets, Deep Neural Network - 100,000 tweets.
The number of tweets chosen in accordance to the time they take to train, corresponding to the accuracy given by each model. Naive Bayes takes the minimum time for training so it is executed first, with the least buffer. It also gives us a higher accuracy for smaller amount of tweets. Support Vector Machine, which takes more time than Naive Bayes to train, is kept second, having medium buffer. Lastly, Deep Neural Network, being the most accurate model, takes the most time to train, and hence is executed at the last, having a huge buffer size. The Deep Neural Network does give us a much higher accuracy, but it does require a lot of data.

A tweet enters the listeners process and it is added to the naive bayes, support vector machine, and deep neural network buffers. When a threshold for training the naive bayes model is reached (currently set to 100) ,the tweets in the naive bayes buffer are trained. The training process ends, but the buffer is not cleared, yet. It is theoretically not possible to retrain a classifier for new classes, therefore this imposes a restriction. Another 100 tweets come into the listener process, and the naive bayes classifier is re-trained for all the 200 tweets. The threshold kept for the support vector machine is 1,000 tweets, therefore, when the number of tweets received reaches 1,000, the support vector machine starts to train, and after its training process, it will be able to predict hashtags that were being predicted by the naive bayes model (since it already consisted of the tweets that were previously been trained by the naive bayes classifier). Therefore, the buffer of the naive bayes (the first 1,000 tweets in the buffer) can now be deleted. Now, the naive bayes model will be trained for the next 900 tweets. The same logic is extended for the deep neural network. The threshold set for the deep neural network model is 100,000, because it takes a lot of time to train it, therefore adequate time should be given to it to train and be constantly used taking into the accuracy decrease of support vector machines when the number of classes increase. When the number of tweets increase to 100,000, the tweets in the buffer for the deep neural network are used to train the neural network, whilst the naive bayes model and the support vector machine model continue to work as before. After the completion of the training process of the neural network, the buffer of the support vector machine (first 100,000) and the buffer of the naive bayes (first 1,000) are cleared, since the deep neural network model is now able to predict the hashtags for the tweets contained in both naive bayes and SVM model. Therefore, after clearing their respective buffers, they can work on newer tweets more efficiently.

![Flowchart for the Listener Process](blob:null/35c26f2c-36a5-4c47-ac95-d86ecb938fe5)

![Flowchart for the Advisor Process](blob:null/92907224-82c5-4b88-b944-fa92ca8a0482)
