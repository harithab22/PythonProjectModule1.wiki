# **Python & Deep Learning**
# **Professor: Dr.Lee**
# **Instructors: Saria /Ashish**

## **Project Team ID:7**
*  Haritha Bheemineni – 8
*  Satya Anusha Pratipati- 18
*  Yamini Dontireddy – 28
*  Vamshi Jakkula -26 

# **Project Title :Fake Job Description Prediction (Real Or Fake)**
## **MOTIVATION**
The aim is to provide a clear picture of the Employment Scam problem to the academic & research community.
## **DESCRIPTION OF THE PROBLEM**
Fake news has evolved into a sizeable industry all over the world and 35% of news read online are fake - its cuts across politics, entertainment, finance and social matters which has high public attention. Websites which deliberately published hoaxes and misleading information popped up across the internet and were often shared on social media to increase their reach. Job and employment is sensitive topic where fake advertisements are misleading naive students and gullible job seekers to share their confidential information (PII) and money and also sizeable economic loss to the human society.
## DATA SET DESCRIPTION
The University of the Aegean published the Employment Scam Aegean Data set. The data contains about 18K real-life job advertisements. The dataset consists of both of real and fake advertisements. This data consists of both textual and meta-information about the jobs such as company profile, logo, industry etc. Using the classification models available in Python, job posting would be filtered based on the 10 job related meta-data provided for each of the job postings.
## **SCOPE**
Scope of this project is to identify few real time scenarios for predictive analytics and understand the reality of the data and will cover the below topics:
	Summarize & Classify Dataset
	Visualizing the Dataset
	Evaluate algorithms like BERT
	Derive predictable insights
## **APPROACH TO SOLVE THE PROBLEM**
## **1.BERT(Bidirectional Encoder Representations from Transformers)**
We took BERT Algorithm to solve our problem. BERT stands for Bidirectional Encoder Representations from Transformers.
•	Bidirectional :Because this model reads text from both directions, left as well as right to gain better understanding of the text. For example, this sentence is read from work Bidirectional because ...as well as...understanding of the text, both directions at same time.

•	Encoder: The architecture deploys already well known encoder-decoder mechanism for carrying out NLP tasks(Like seq2seq)

•	Representations ;Encoder decoder architecture is represented using Transformers.

•	Transformers: The key component of the Transformer is the Multi-Head Attention block. Transformer is a combination of Attention + Normalization + Masked attention in decoder phase.
BERT works by randomly masking word tokens and representing each masked word with a vector based on its context. The two applications of BERT are “pre-training” and “fine-tuning”.

**Advantages :**

•	BERT outperforms the state-of-the-art across a wide variety of tasks under general language understanding like natural language inference, sentiment analysis, question answering, paraphrase detection and linguistic acceptability.

•	This model can be used for a wide variety of language tasks. If we want to fine-tune the original model based on our own dataset, we can do so by just adding a single layer on top of the core model.

•	BERT models can be applied to both organic search results and featured snippets.
 
**Disadvantages :**

•	BERT lacks the ability to handle long text sequence. By default, BERT supports up to 512 token. 

•	It is very compute-intensive at inference time, meaning that if you want to use it in production at scale, it can become costly.

## 2. Glove Technique 

The model utilizes the main beneﬁt of count data — the ability to capture global statistics — while simultaneously capturing the meaningful linear substructures prevalent in recent log-bilinear prediction-based methods like word2vec. As a result, GloVe becomes a global log-bilinear regression model for the unsupervised learning of word representations that outperforms other models on word analogy, word similarity, and named entity recognition tasks.

 **Advantages:**

•	Fast training

•	Scalable to huge corpora

•	Good performance even with small corpus, and small vectors

•	Early stopping. We can stop training when improvements become small.

•	Learning semantics and grammar information, taking into account the context of the words, and the information of the global corpus

•	The resulting word vector dimension is small, saving storage and computing resources

•	Versatile, can be applied to variousNLP In the mission

**Disadvantages:**

•	Uses a lot of memory: the fastest way to construct a term-cooccurrence matrix is to keep it in RAM as a hash map and perform cooccurrence increments in a global manner

•	Sometimes quite sensitive to initial learning rate

•	Words and vectors are one-to-one relationships that do not solve the problem of polysemous words

•	Glove is also a static model. Although it is versatile, it cannot be dynamically optimized for specific tasks.

## **3.Countvec Technique :**

The CountVectorizer provides a simple way to both tokenize a collection of text documents and build a vocabulary of known words, but also to encode new documents using that vocabulary.It provides a powerful way to extract and represent features from the text data. It allows you to control your n-gram size, perform custom preprocessing, custom tokenization, eliminate stop words and limit vocabulary size
With CountVectorizer we are converting raw text to a numerical vector representation of words and n-grams. This makes it easy to directly use this representation as features (signals) our tasks such as for text classification and clustering.

**Advantages :**

•	CountVectorizer is used to transform a corpora of text to a vector of term / token counts. 

•	It also provides the capability to preprocess your text data prior to generating the vector representation making it a highly flexible feature representation module for text.

##**Disadvantages:**!

•	The count vectorizer  focus only on the count, they just only take care of how many times a word appeared in the corpus , they just don’t care about the order .

•	This model leads to a few problems mainly that common words like “a”,”the”,”and”,”an” etc will appear most of the time and other words that carry the topic information of our document will be less frequent. For instance if you’re training a classifier to identify documents related to AI you don’t want it to learn words like “a” and “the” because they’ll be in every single document (both related to AI and not related documents). 

## **EXECUTION INSTRUCTIONS**

•	We used Google Colab to run our code

•	We imported all required libraries and downloaded nltk.download('stopwords'), !pip install -q transformers,!pip install -q pytorch_pretrained_bert and nltk.download('punkt') in order to make use of some of the functionalities.

# **EXECUTION & OBSERVATIONS**

**1.Firstly, we performed exploratory data analysis of tweets**


•	Checked for Missing Values
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Readingthedata.png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/missingvalues_check.png)

•	Extracted Text Features
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(8).png)

•	Extracted Categorical Features
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(9).png)
•	Visualized categorical variable by target
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(10).png)

![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(11).png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(12).png)

•	Compared Number of Characters in the fake post and real post by considering  several parameters(Company profile, Description, Requirements, Benefits)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(13).png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(14).png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(15).png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(16).png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(17).png)
![](https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(18).png)
![]((https://github.com/harithab22/PythonProjectModule1/raw/master/Screenshots/screenshots/Screenshot%20(19).png))


Here, we observed the distribution of words in Requirements/Benefits/Description of the fake and real post are similar.
Fake post has less words in the company profile while real post has more words.

**2.Data preprocessing**

•	Performed Ngrams Analysis to eliminate  punctuations, stop words or numbers.
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(20).png)
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(21).png)


•	Text cleaning : Made text to lowercase, removed text in square brackets, removed  links, removed punctuation and removed words containing numbers.
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(22).png)

•	Tokenizer: Applied tokenizer5 and removed stop words belonging to English words .
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(23).png)
## **3.Countvec Technique :**

The CountVectorizer provides a simple way to both tokenize a collection of text documents and build a vocabulary of known words, but also to encode new documents using that vocabulary.It provides a powerful way to extract and represent features from the text data. It allows you to control your n-gram size, perform custom preprocessing, custom tokenization, eliminate stop words and limit vocabulary size
## **How it works:**
With CountVectorizer we are converting raw text to a numerical vector representation of words and n-grams. This makes it easy to directly use this representation as features (signals) our tasks such as for text classification and clustering.

**Why CountVec :**

•	CountVectorizer is used to transform a corpora of text to a vector of term / token counts. 

•	It also provides the capability to preprocess your text data prior to generating the vector representation making it a highly flexible feature representation module for text.


**3.Baseline Model :**

•	Enumerated the splits and summarized the distributions
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(24).png)
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(25).png)
•	Applied  Count Vectorizer Model 

We observed simple Logistic Regression model performed well as  we got AUC mean score of 0.85. AUC, or Area Under Curve, is a metric for binary classification
**Disadvantages:**!

•	The count vectorizer  focus only on the count, they just only take care of how many times a word appeared in the corpus , they just don’t care about the order .

•	This model leads to a few problems mainly that common words like “a”,”the”,”and”,”an” etc will appear most of the time and other words that carry the topic information of your document will be less frequent. For instance if you’re training a classifier to identify documents related to AI you don’t want it to learn words like “a” and “the” because they’ll be in every single document (both related to AI and not related documents). 

**4.GloVe Model:**
## 2. Glove Technique 
GloVe stands for global vectors for word representation. It is an unsupervised learning algorithm developed by Stanford for generating word embeddings by aggregating global word-word co-occurrence matrix from a corpus
## **How it works:**
The GloVe model learns word vectors by examining word co-occurrences within a text corpus. Before we train the actual model, we need to construct a co-occurrence matrix X, where a cell Xij is a “strength” which represents how often the word i appears in the context of the word j. We run through our corpus just once to build the matrix X, and from then on use this co-occurrence data in place of the actual corpus. We will construct our model based only on the values collected in X

 **why Glove:**

•	Fast training

•	Scalable to huge corpora

•	Good performance even with small corpus, and small vectors

•	Early stopping. We can stop training when improvements become small.

•	Learning semantics and grammar information, taking into account the context of the words, and the information of the global corpus

•	The resulting word vector dimension is small, saving storage and computing resources

•	Versatile, can be applied to variousNLP In the mission

•	we used GloVe pretrained corpus model to represent our words. It is available in 3 varieties :50D ,100D and 200 Dimensional. We  tried  200 D here.
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(26).png)

•	splitted the data for glove and Loaded the Glove vectors in a dictionary.

•	Created a simple 2 layer sequential neural net on Glove features 
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(27).png)
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(28).png)
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(29).png)

Here, we observed by applying simple 2 layer sequential neural network on Glove features we got AUC  score of 0.84 which is same as CountVec.
**Disadvantages:**

•	Uses a lot of memory: the fastest way to construct a term-cooccurrence matrix is to keep it in RAM as a hash map and perform cooccurrence increments in a global manner

•	Sometimes quite sensitive to initial learning rate

•	Words and vectors are one-to-one relationships that do not solve the problem of polysemous words

•	Glove is also a static model. Although it is versatile, it cannot be dynamically optimized for specific tasks.

**5.Simple Bert Implementation**

•	Applied the cleaning function to both test and training datasets.
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(30).png)
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(31).png)
![](https://github.com/harithab22/PythonProjectModule1/blob/master/Screenshots/screenshots/Screenshot%20(32).png)


•	Tried First 2000 sample and  applied the BERT model

Her, we got AUC score as 0.8 and is based on the only 2000 sample. we can improve our score by using full dataset and train the BERT model on deep learning libraries.



**Contribution:**
* Design :Haritha Bheemineni
* Code Execution :Satya Anusha PratiPati/Yamini Dontireddy
* User Manuals:Vamshi Jakkula













