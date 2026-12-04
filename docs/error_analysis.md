# Error analysis

What the two models get wrong on the 872 test sentences, from the run in
[reports/metrics.md](../reports/metrics.md). The baseline here is TF-IDF with logistic
regression trained on the same 4,000 phrases as DistilBERT.

`python scripts/train.py` writes every misclassified sentence to `reports/misclassified.md`.
That file stays on your machine: SST-2's authors state no licence, so this page quotes only a
few sentences (the dataset's own lowercase, spaced-out text). They are not covered by this
repository's MIT licence.

## The mistakes in numbers

| | Sentences | With a negation word | With a contrast word | Mean length (words) |
|---|---:|---:|---:|---:|
| All test sentences | 872 | 21% | 16% | 19.5 |
| Only the baseline wrong | 158 | 27% | 21% | 20.5 |
| Both models wrong | 48 | 33% | 23% | 21.6 |
| Only the fine-tuned model wrong | 54 | 13% | 17% | 20.1 |

Negation words: *n't, not, no, never, nothing*. Contrast words: *but, though, although,
however, yet, despite*. Counted over `reports/misclassified.md` with these word lists.

- DistilBERT fixes 158 of the baseline's 206 mistakes and makes 54 new ones.
- Sentences with a negation are over-represented among the baseline's mistakes and even more
  among the ones both models make; among DistilBERT's own mistakes they are rarer than in the
  test set. Length makes little difference. The baseline does not even see *n't*, as the next
  section explains.
- The baseline leans positive: it calls 132 negative sentences positive and only 74 positive
  ones negative. Its training sample is 56.5% positive, against 50.9% in the test set.
  DistilBERT's mistakes are balanced (48 and 54).

## Only the baseline wrong: words without their order

The baseline adds up one weight per word or word pair, wherever the word stands and whatever
it means there. Some words it never sees at all. Its tokenizer, scikit-learn's default, keeps
only runs of two or more letters or digits, so it drops one-letter words such as *a* and *i*,
and the *n't* of a negation: SST-2 writes *isn't* as *is n't*, and the apostrophe splits *n't*
into *n* and *t*. That is the most common negation word in the training sample (124 of the
4,000 phrases) and as common as *not* in the test set (66 sentences each). *not* and *no* it
does see, and both are among its strongest negative words.

> the movie is n't just hilarious : it 's witty and inventive , too , and in hindsight , it is
> n't even all that dumb .

Positive, but the baseline gives it 0.25; DistilBERT gives 0.99. Without the *n't*, the
baseline reads *the movie is just hilarious … it is even all that dumb*. What pulls it down
most is *too*, its strongest negative word, which here means *also*; then *just*, and even the
pairs *the movie* and *movie is*. *dumb* weighs little, and *hilarious*, *witty* and
*inventive* are not enough to win.

The opposite happens when the verdict comes after a *but*:

> impostor has a handful of thrilling moments and a couple of good performances , but the movie
> does n't quite fly .

Negative; DistilBERT reads the verdict (0.02). The baseline counts *good*, *performances* and
*moments* in favour, and reads the verdict as *does quite fly*, where *quite* counts in favour
too: 0.74 positive. And a word the baseline never saw counts for nothing: *giggle* is in none
of the 4,000 training phrases and *a* is dropped, so *a giggle a minute .* (positive) is judged
on *minute* alone, a word with a negative weight, at 0.22. DistilBERT gives it 0.99: its
pretraining on a large amount of English already gave *giggle* a meaning.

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

The 48 sentences both get wrong are the longest and hold the most negations and contrasts.
Many judge the film by comparison or irony, which neither model follows:

> i 'll bet the video game is a lot more fun than the film .

Negative, but both say positive (0.70 and 0.99). The baseline counts *fun* and *film* in
favour; DistilBERT does not follow the comparison either, and still says 0.80 with *work* in
place of *fun*. Others carry a label a reader could dispute: *hilariously inept and ridiculous .* is labeled positive (a film that is fun because
it is bad), and both models say negative. Some mistakes of every model come from labels like
this, so no model can reach 100% on SST-2.

## What would help

- **More data for both.** The baseline gains 5 F1 points (0.782 to 0.831) from all 67,349
  phrases instead of 4,000. DistilBERT was trained on the same 4,000 only, for two epochs; a
  GPU run on all the phrases would show how much it gains.
- **A validation split.** Training loss fell from 0.43 to 0.18 between the two epochs. Without
  a separate validation split, this run cannot tell whether a third epoch would help or
  overfit.
- **Let the baseline see *n't*.** A token pattern that keeps *n't* and one-letter words would
  give the baseline the negations it now misses. It needs a new run, so every baseline number
  would change.
- **The decision threshold.** Both models use 0.5. The baseline's lean to positive suggests a
  higher threshold would suit it, chosen on a validation split, never on the test sentences.
