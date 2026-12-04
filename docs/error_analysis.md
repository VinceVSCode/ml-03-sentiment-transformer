# Error analysis

What the two models get wrong on the 872 test sentences, from the run in
[reports/metrics.md](../reports/metrics.md). The baseline here is its cleaning step, TF-IDF
and logistic regression, trained on the same 4,000 phrases as DistilBERT.

`python scripts/train.py` writes every misclassified sentence to `reports/misclassified.md`.
That file stays on your machine: SST-2's authors state no licence, so this page quotes only a
few sentences (the dataset's own lowercase, spaced-out text). They are not covered by this
repository's MIT licence.

## The mistakes in numbers

| | Sentences | With a negation word | With a contrast word | Mean length (words) |
|---|---:|---:|---:|---:|
| All test sentences | 872 | 21% | 16% | 19.5 |
| Only the baseline wrong | 146 | 26% | 22% | 20.5 |
| Both models wrong | 49 | 33% | 22% | 21.2 |
| Only the fine-tuned model wrong | 53 | 13% | 17% | 20.5 |

Negation words: *n't, not, no, never, nothing*. Contrast words: *but, though, although,
however, yet, despite*. Counted over `reports/misclassified.md` with these word lists.

- DistilBERT fixes 146 of the baseline's 195 mistakes and makes 53 new ones.
- Sentences with a negation are over-represented among the baseline's mistakes and even more
  among the ones both models make; among DistilBERT's own mistakes they are rarer than in the
  test set. Length makes little difference. The next section shows why a negation still
  trips the baseline, although its cleaning step lets it see *n't*.
- The baseline leans positive: it calls 124 negative sentences positive and only 71 positive
  ones negative. Its training sample is 56.5% positive, against 50.9% in the test set.
  DistilBERT's mistakes are balanced (48 and 54).

## Only the baseline wrong: words without their order

The baseline adds up one weight per word or word pair, wherever the word stands and whatever
it means there.

Its cleaning step makes sure it sees negations. scikit-learn's default tokenizer keeps only
runs of two or more letters or digits, and SST-2 writes *isn't* as *is n't*, so without the
step the apostrophe would split *n't* into *n* and *t*, and both would be dropped. That is
the most common negation word in the training sample (124 of the 4,000 phrases) and as common
as *not* in the test set (66 sentences each). Written out as *not*, it now counts: *not* is
the baseline's second strongest negative word, after *too*. Compared with the same baseline
without the step, it gets 21 sentences right that it got wrong, 9 of them with *n't*, such
as one whose verdict is *does n't serve up a whole lot of laughs*. It gets 10 new ones wrong,
4 of them with *n't*. F1 rises from 0.782 to 0.793.

But a negation counts against a sentence wherever it stands, even when it turns a complaint
into praise:

> the movie is n't just hilarious : it 's witty and inventive , too , and in hindsight , it is
> n't even all that dumb .

Positive, but the baseline gives it 0.07; DistilBERT gives 0.99. The baseline reads *the movie
is not just hilarious … it is not even all that dumb*, and both *not*s pull it down, although
the second one makes *dumb* a compliment. Next come *too*, which here means *also*, and
*just*. *hilarious*, *witty* and *inventive* are not enough to win. Without the cleaning step
the baseline could not see the *not*s, and gave the sentence 0.25: still wrong, because of
the other words.

The opposite happens when the verdict comes after a *but*:

> impostor has a handful of thrilling moments and a couple of good performances , but the movie
> does n't quite fly .

Negative; DistilBERT reads the verdict (0.02). The baseline counts *good*, *performances*,
*quite* and *moments* in favour. The verdict's *does not* now counts against, but not enough:
0.57 positive (0.74 without the cleaning step, when it read *does quite fly*).

A word the baseline never saw counts for nothing. *giggle* is in none of the 4,000 training
phrases, and one-letter words such as *a* are still dropped, so *a giggle a minute .*
(positive) is judged on *minute* alone, a word with a negative weight, at 0.23. DistilBERT
gives it 0.99: its pretraining on a large amount of English already gave *giggle* a meaning.

## Only the fine-tuned model wrong: tone and genre

DistilBERT's own mistakes are rarely about negation. They are about tone that the words
contradict, praise in words that sound negative, and words it did not learn:

- Sarcasm at the end of a long list of positive words, such as a film that is *inoffensive ,
  cheerful* and more, then *about as exciting as a sunburn*: true negative, DistilBERT 0.997
  positive.
- Two horror reviews praise a film as *creepy* and *scary*; DistilBERT calls both negative
  (0.04 and 0.05). With *best , funniest* in place of *creepiest , scariest*, the second one
  gets 0.997.
- *the film is quiet , threatening and unforgettable .* is praise for a thriller; DistilBERT
  gives it 0.03. The word it gets wrong is *unforgettable*, not *threatening*: *the film is
  unforgettable .* alone gets 0.02. *unforgettable* is in none of the 4,000 training phrases.
- Faint or mixed praise, such as *funny but perilously slight .*, labeled positive: DistilBERT
  gives it 0.02. A human reader could side with either.

## Both models wrong: comparisons and labels

The 49 sentences both get wrong are the longest and hold the most negations.
Many judge the film by comparison or irony, which neither model follows:

> i 'll bet the video game is a lot more fun than the film .

Negative, but both say positive (0.73 and 0.99). The baseline counts *fun* and *film* in
favour; DistilBERT does not follow the comparison either, and still says 0.80 with *work* in
place of *fun*. Others carry a label a reader could dispute: *hilariously inept and
ridiculous .* is labeled positive (a film that is fun because it is bad), and both models say
negative. Some mistakes of every model come from labels like
this, so no model can reach 100% on SST-2.

## What would help

- **More data for both.** The baseline gains 4 F1 points (0.793 to 0.835) from all 67,349
  phrases instead of 4,000. DistilBERT was trained on the same 4,000 only, for two epochs; a
  GPU run on all the phrases would show how much it gains.
- **A validation split.** Training loss fell from 0.43 to 0.18 between the two epochs. Without
  a separate validation split, this run cannot tell whether a third epoch would help or
  overfit.
- **Negation in context for the baseline.** Seeing *not* is not enough when the baseline
  cannot tell what it negates. Word pairs such as *not funny* help only when the pair was in
  the training sample; longer n-grams or a model that reads in order would do more.
- **The decision threshold.** Both models use 0.5. The baseline's lean to positive suggests a
  higher threshold would suit it, chosen on a validation split, never on the test sentences.
