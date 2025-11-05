# Important Note About the Dataset

## Dataset Characteristics

The `fake_or_real_news.csv` dataset is **NOT** about detecting false information vs truth.

**What it actually classifies:**

- **REAL** = Mainstream news sources (Reuters, Washington Post, etc.)
- **FAKE** = Partisan/opinion sites (political blogs, opinion pieces)

**Dataset context:**

- From 2016 US election period
- Very domain-specific (US politics)
- Learns writing style and source patterns, not factual accuracy

## Why Your Inputs Are All Classified as FAKE

Your test inputs are:

1. Generic news-style text
2. Not from known mainstream sources
3. Missing the specific language patterns from the training data

The model learned to recognize:

- Specific news outlets' writing styles
- Political terminology from 2016
- Source credibility markers (bylines, locations, quotes from officials)

## Solutions

### Option 1: Use inputs that match the dataset domain

Test with actual 2016 US political news articles from:

- Mainstream sources → should predict REAL
- Partisan blogs → should predict FAKE

### Option 2: Get a better dataset for general fake news detection

Try datasets that focus on:

- **Fact-checking** (true vs false claims)
- **Clickbait detection** (sensational vs informative)
- **Misinformation** (accurate vs inaccurate information)

Recommended datasets:

- LIAR dataset (fact-checking)
- FakeNewsNet (social media fake news)
- ISOT Fake News Dataset (general fake news with fact-checked labels)

### Option 3: Create your own labeled dataset

Collect and label news based on:

- Factual accuracy (verified claims)
- Source credibility
- Sensationalism vs objectivity

## Current Model Performance

**On the original dataset test set: 94.8% accuracy**

This means it's very good at distinguishing mainstream vs partisan sources from that era.

**On your generic inputs: Poor performance**

Because they don't match the domain the model was trained on.

## Recommendation

For a general-purpose fake news detector that works on any news text, you need a different dataset that labels articles based on factual accuracy rather than source type.

Would you like me to help you:

1. Find and download a better dataset for general fake news detection?
2. Modify the model to work with different types of inputs?
3. Create a hybrid approach using multiple signals?
