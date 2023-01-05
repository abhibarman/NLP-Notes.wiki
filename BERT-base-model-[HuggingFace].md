* Pretrained model on English language using a masked language modeling (MLM) objective. Pretrained model on English language using a masked language modeling (MLM) objective.
* BERT is a transformers model pretrained on a large corpus of English data in a self-supervised fashion. This means it was pretrained on the raw texts only, with no humans labeling them in any way (which is why it can use lots of publicly available data) with an automatic process to generate inputs and labels from those texts.
* More precisely, it was pretrained with two objectives:

> 1. Masked language modeling (MLM): taking a sentence, the model randomly masks 15% of the words in the input then run the entire masked sentence through the model and has to predict the masked words. This is different from traditional recurrent neural networks (RNNs) that usually see the words one after the other, or from autoregressive models like GPT which internally masks the future tokens. It allows the model to learn a bidirectional representation of the sentence.
> 2. Next sentence prediction (NSP): the models concatenates two masked sentences as inputs during pretraining. Sometimes they correspond to sentences that were next to each other in the original text, sometimes not. The model then has to predict if the two sentences were following each other or not.

# Training procedure
#     Preprocessing
* The texts are lowercased and tokenized using WordPiece and a vocabulary size of 30,000
* [CLS] Sentence A [SEP] Sentence B [SEP]
* The only constrain is that the result with the two "sentences" has a combined length of less than 512 tokens.

The details of the masking procedure for each sentence are the following:

* 15% of the tokens are masked.
* In 80% of the cases, the masked tokens are replaced by [MASK].
* In 10% of the cases, the masked tokens are replaced by a random token (different) from the one they replace.
* In the 10% remaining cases, the masked tokens are left as is.

# Pretraining
* trained on 4 cloud TPUs in Pod configuration (16 TPU chips total) for one million steps with a batch size of 256
* Max Sequence Length = 128 tokens for 90% of the steps and 512 for the remaining 10%. 
* optimizer =Adam 
* learning rate = 1e-4,
* weight decay of = 0.01, 
* learning rate warmup = 10,000 steps 
* linear decay of the learning rate after.