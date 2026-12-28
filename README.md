[... earlier output omitted: 394 lines, 37304 characters dropped from the start ...]

- [SentencePiece](https://github.com/google/sentencepiece) - language-agnostic tokenizer with BPE and Unigram models.
- [Byte-pair encoding (BPE)](https://arxiv.org/abs/1508.07909) - subword units introduced to neural machine translation by Sennrich et al. [Unigram LM](https://arxiv.org/abs/1804.10959) is a probabilistic alternative.
- [Stanza](https://github.com/stanfordnlp/stanza) - tokenization, lemma, and morphology for 70+ languages.
- [UDPipe](https://github.com/ufal/udpipe) - tokenization, tagging, lemmatization, parsing for Universal Dependencies.
- [Morfessor](https://github.com/aalto-speech/morfessor) - unsupervised morphological segmentation.
Tokenizer research and architecture (also see [Language Models](#language-models-for-nlp)):

- [Tokenizers](https://github.com/huggingface/tokenizers) - fast Rust implementations of BPE, WordPiece, Unigram.
- [ByT5](https://arxiv.org/abs/2105.13626) - tokenizer-free byte-level model.
- [CANINE](https://arxiv.org/abs/2103.06874) - tokenization-free encoder operating on Unicode characters.
- [How Good is Your Tokenizer?](https://arxiv.org/abs/2012.15613) - tokenizer fairness across languages.
- [Byte Latent Transformer (BLT)](https://arxiv.org/abs/2412.09871) (Meta, 2024) - dynamic byte-level patching that matches BPE-tokenized models at scale; revives the tokenizer-free direction.
- [SuperBPE](https://arxiv.org/abs/2503.13423) (2025) - superword tokenization that improves on BPE for downstream tasks.
- [Over-Tokenized Transformer](https://arxiv.org/abs/2501.16975) (ICML 2025) - decouples input and output vocabularies; shows a log-linear relationship between input vocabulary size and training loss, scaling vocabulary independently of model size.
- [Foundations of Tokenization](https://arxiv.org/abs/2407.11606) (ICLR 2025) - first formal unified framework for tokenizer models using stochastic-map category theory; establishes conditions for statistical consistency.
- [The Token Tax: Systematic Bias in Multilingual Tokenization](https://arxiv.org/abs/2509.05486) (2025) - quantifies how tokenization fertility predicts model accuracy across languages, exposing structural cost penalties for morphologically complex and low-resource languages.
- [Reducing Tokenization Premiums for Low-Resource Languages](https://arxiv.org/abs/2601.13328) (2026) - post-hoc vocabulary additions that coalesce multi-token character sequences for low-resource languages, reducing inference cost without retraining.

### POS Tagging and Dependency Parsing

[Back to Top](#contents)

- [Universal Dependencies](https://universaldependencies.org/) - cross-linguistically consistent treebanks, 100+ languages.
- [spaCy](https://spacy.io/) and [Stanza](https://github.com/stanfordnlp/stanza) - production parsers across many languages.
- [Deep Biaffine Attention for Neural Dependency Parsing](https://arxiv.org/abs/1611.01734) - foundational neural parsing architecture.
- [Trankit](https://github.com/nlp-uoregon/trankit) - light-weight transformer-based multilingual NLP toolkit.
- [Self-Attentive Constituency Parsing (Kitaev & Klein)](https://arxiv.org/abs/1805.01052) - strong neural constituency parser.

### Named Entity Recognition and Information Extraction

[Back to Top](#contents)

Foundational and neural:

- [CoNLL-2003 NER](https://aclanthology.org/W03-0419/) - canonical English NER benchmark.
- [Neural Architectures for NER (Lample et al.)](https://arxiv.org/abs/1603.01360) - BiLSTM-CRF, the long-time go-to NER architecture.
- [Flair](https://github.com/flairNLP/flair) - contextual string embeddings, strong NER across languages.
- [spaCy NER](https://spacy.io/usage/linguistic-features#named-entities) - production-ready.
- [repostal](https://github.com/brightertiger/repostal) - multilingual address parser (token labelling into house number, road, city, postcode, ...) with a small transformer on CPU via ONNX Runtime; pip and npm install.

Open and instruction-following IE:

- [Universal NER](https://arxiv.org/abs/2308.03279) - instruction-tuned LM for open-set NER across languages.
- [GLiNER](https://arxiv.org/abs/2311.08526) (2023) - small, generalist NER model that handles arbitrary entity types at inference.
- [GoLLIE](https://arxiv.org/abs/2310.03668) - guideline-following information extraction with LMs.

LLM-based:

- [GPT-NER](https://arxiv.org/abs/2304.10428) - LLMs for named entity recognition.
- [LinkNER](https://arxiv.org/abs/2402.10573) (2024) - uses a local NER model’s uncertainty to decide when to consult an LLM.
- [Generative NER in the Era of LLMs](https://arxiv.org/abs/2601.17898) (2026) - eight open LLMs across four NER benchmarks; PEFT with structured outputs matches encoder-based NER.

### Coreference Resolution

[Back to Top](#contents)

- [End-to-End Neural Coreference (Lee et al.)](https://arxiv.org/abs/1707.07045) - foundation for modern neural coreference.
- [SpanBERT](https://arxiv.org/abs/1907.10529) - span-based pretraining; strong coreference baseline.
- [coref-hoi](https://github.com/lxucs/coref-hoi) - higher-order inference coreference.
- [maverick-coref](https://github.com/SapienzaNLP/maverick-coref) (2024) - efficient coreference matching the best larger systems.
- [LingMess](https://arxiv.org/abs/2205.12644) - linguistically-motivated category-based coreference scoring.
LLM-based:

- [Assessing the Capabilities of Large Language Models in Coreference: An Evaluation](https://aclanthology.org/2024.lrec-main.145/) (2024) - evaluates LLMs on coreference resolution.
- [Multilingual Coreference Shared Task: Can LLMs Dethrone Traditional Approaches?](https://arxiv.org/abs/2509.17796) (2025) - 9 systems across 4 LLM-based and 5 traditional approaches; traditional methods still lead but LLMs are closing the gap.

### Text Classification and Sentiment Analysis

[Back to Top](#contents)

- [fastText classifier](https://arxiv.org/abs/1607.01759) - strong, fast linear baseline.
- [Stanford Sentiment Treebank (SST)](https://nlp.stanford.edu/sentiment/) - fine-grained sentiment labels over constituency trees. [Dataset files](https://huggingface.co/datasets/stanfordnlp/sst/tree/main).
- [SetFit](https://github.com/huggingface/setfit) - few-shot text classification without prompts.
- [DeBERTaV3](https://arxiv.org/abs/2111.09543) - encoder pretraining with replaced-token detection and gradient-disentangled embedding sharing.
- [PySS3](https://github.com/sergioburdisso/pyss3) - white-box, interpretable text classifier.
- [ChatGPT Outperforms Crowd Workers for Text-Annotation Tasks](https://pmc.ncbi.nlm.nih.gov/articles/PMC10372638/) (2023) - compares ChatGPT with crowd workers on five text annotation tasks.

Historical implementation:

- [FastFit](https://github.com/IBM/fastfit) *(archived)* - few-shot text classification for many-class settings.

### Topic Modeling

[Back to Top](#contents)

- [Latent Dirichlet Allocation (Blei et al.)](https://www.jmlr.org/papers/volume3/blei03a/blei03a.pdf) - foundational topic model.
- [gensim](https://radimrehurek.com/gensim/) - LDA, LSI, HDP in Python.
- [BigARTM](https://github.com/bigartm/bigartm) - fast regularized topic modeling.
- [BERTopic](https://github.com/MaartenGr/BERTopic) - clustering-based topic modeling on top of contextual embeddings; common modern default.
- [Top2Vec](https://github.com/ddangelov/Top2Vec) - jointly learns topic and document vectors.
- [CorEx Topic](https://github.com/gregversteeg/corex_topic) - hierarchical topic modeling with anchor words.

### Summarization

[Back to Top](#contents)

- [TextRank](https://web.eecs.umich.edu/~mihalcea/papers/mihalcea.emnlp04.pdf) - extractive graph-based summarization.
- [Pointer-Generator Networks (See et al.)](https://arxiv.org/abs/1704.04368) - foundational neural abstractive summarization.
- [PEGASUS](https://arxiv.org/abs/1912.08777) - gap-sentences pretraining for summarization.
- [BART](https://arxiv.org/abs/1910.13461) - widely used denoising seq2seq baseline.
- [BookSum](https://arxiv.org/abs/2105.08209) and [SCROLLS](https://arxiv.org/abs/2201.03533) - long-document summarization benchmarks.
LLM-based:

- [Benchmarking LLMs for News Summarization](https://arxiv.org/abs/2301.13848) - LLMs vs fine-tuned summarizers.
- [Element-Aware Summarization with LLMs](https://arxiv.org/abs/2305.13412) - structured prompting for summarization.
- [Understanding LLM Reasoning for Abstractive Summarization](https://arxiv.org/abs/2512.03503) (2025) - explicit reasoning improves fluency but hurts factual grounding; longer reasoning budgets can harm faithfulness.

### Machine Translation

[Back to Top](#contents)

Statistical and foundational neural:

- [Moses](http://statmt.org/moses/) - reference statistical MT system.
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) - transformer; reset the field.
- [Marian NMT](https://github.com/marian-nmt/marian) - efficient C++ NMT framework.
- [Fairseq](https://github.com/facebookresearch/fairseq) *(archived)* - original PyTorch sequence modeling toolkit for reproducing earlier WMT and sequence-to-sequence experiments.
- [Noisy Parallel Data Alignment](https://aclanthology.org/2023.findings-eacl.111/) (EACL 2023 Findings) - extends awesome-align with OCR noise simulation and structural biasing for word alignment in noisy low-resource and endangered-language parallel corpora.

Massively multilingual:

- [NLLB-200](https://arxiv.org/abs/2207.04672) - MT for 200 languages.
- [MADLAD-400](https://arxiv.org/abs/2309.04662) - 400+ language MT.
- [SeamlessM4T](https://arxiv.org/abs/2308.11596) - speech and text MT, 100+ languages.

Evaluation:

- [COMET](https://github.com/Unbabel/COMET) - learned machine translation evaluation metrics, with reference-based and reference-free models.
- [sacrebleu](https://github.com/mjpost/sacrebleu) - reproducible BLEU/chrF/TER scoring.
- [BERTScore](https://github.com/Tiiiger/bert_score) - similarity-based generation metric.

LLM-based:

- [Is ChatGPT a Good Translator?](https://arxiv.org/abs/2301.08745) - LLMs as machine translation systems.
- [Adapting LLMs for Document-Level MT](https://arxiv.org/abs/2401.06468) (2024) - LLMs for context-aware translation.
- [GPT-4 vs. Human Translators](https://arxiv.org/abs/2407.03658) (2024) - compares translation errors across language pairs, domains, and levels of translator expertise.
- [Multilingual MT with Open LLMs at Practical Scale](https://arxiv.org/abs/2502.02481) (2025) - benchmarks sub-10B open LLMs on 28-language MT; matches GPT-4-turbo and Google Translate.
- [Bridging the Linguistic Divide: Survey on LLMs for MT](https://arxiv.org/abs/2504.01919) (2025) - survey of how instruction-following, in-context learning, and preference alignment have restructured MT methodology.
- [Translate-and-Revise: Boosting Large Language Models for Constrained Translation](https://aclanthology.org/2024.ccl-1.82/) (CCL 2024) - Checks translations for unmet lexical or structural constraints and prompts an LLM to revise them.

### Question Answering and Reading Comprehension

[Back to Top](#contents)

Datasets and foundational systems:

- [SQuAD / SQuAD 2.0](https://rajpurkar.github.io/SQuAD-explorer/) - extractive reading comprehension.
- [Natural Questions](https://github.com/google-research-datasets/natural-questions) - real-user questions over Wikipedia.
- [HotpotQA](https://hotpotqa.github.io/) - multi-hop reasoning.
- [TriviaQA](http://nlp.cs.washington.edu/triviaqa/) - distantly-supervised QA.
- [DrQA](https://github.com/facebookresearch/DrQA) *(archived)* - foundational system combining Wikipedia retrieval with extractive reading comprehension.
- [Document-QA](https://github.com/allenai/document-qa) - multi-paragraph reading comprehension.

Modern open-domain QA:

- [DPR](https://arxiv.org/abs/2004.04906) and [FiD](https://arxiv.org/abs/2007.01282) - retrieve-then-read; the standard pre-LLM open-domain QA pipeline.
- [Atlas](https://arxiv.org/abs/2208.03299) - retrieval-augmented LM for few-shot QA.
- See also [Retrieval and Embeddings](#retrieval-and-embeddings).

LLM-era:

- [FLARE: Active Retrieval Augmented Generation](https://aclanthology.org/2023.emnlp-main.495/) (2023) - retrieves information when upcoming generated text is uncertain.
- [Self-RAG](https://arxiv.org/abs/2310.11511) (2023) - retrieval, generation, and self-critique.
- [OpenScholar](https://arxiv.org/abs/2411.14199) (2024; Nature, 2026) - retrieval-augmented scientific question answering with citation-backed literature synthesis and the ScholarQABench evaluation dataset; [code and models](https://github.com/AkariAsai/OpenScholar).

### Information Extraction Beyond NER

[Back to Top](#contents)

- [OpenIE 6](https://github.com/dair-iitd/openie6) - schema-free open information extraction.
- [Template-Based Information Extraction without the Templates](https://aclanthology.org/P11-1098/)
- [Privee: An Architecture for Automatically Analyzing Web Privacy Policies](https://www.sebastianzimmeck.de/zimmeckAndBellovin2014Privee.pdf)
- [REBEL](https://github.com/Babelscape/rebel) - end-to-end relation extraction.
- [DocRED](https://github.com/thunlp/DocRED) - document-level relation extraction benchmark.
- [LLMs for Semantic Role Labeling](https://arxiv.org/abs/2506.05385) (2025) - generative LLMs with RAG and self-correction surpass encoder-decoder BERT-style models on SRL in English and Chinese.
- [Adapting LLMs for Minimal-edit Grammatical Error Correction](https://arxiv.org/abs/2506.13148) (2025) - proposes an error-rate training schedule for adapting decoder-only models to minimal-edit English correction.
- [GLiNER2](https://aclanthology.org/2025.emnlp-demos.10/) (2025) - schema-driven encoder model for named entity recognition, text classification, and structured information extraction with CPU-efficient inference; [code and models](https://github.com/fastino-ai/GLiNER2).

### Retrieval and Embeddings

[Back to Top](#contents)

Dense and late-interaction retrieval, increasingly the substrate for QA and IR:

- [DPR (Dense Passage Retrieval)](https://arxiv.org/abs/2004.04906) - dual-encoder retrieval baseline.
- [ColBERT](https://arxiv.org/abs/2004.12832) and [ColBERTv2](https://arxiv.org/abs/2112.01488) - late-interaction retrieval; strong on out-of-domain.
- [E5](https://arxiv.org/abs/2212.03533) and [E5-Mistral](https://arxiv.org/abs/2401.00368) - widely used dense embedding families.
- [BGE](https://github.com/FlagOpen/FlagEmbedding) and [BGE-M3](https://arxiv.org/abs/2402.03216) (2024) - embedding tools and a multilingual model supporting dense, sparse, and multi-vector retrieval.
- [Nomic Embed](https://arxiv.org/abs/2402.01613) (2024) - fully open, reproducible embedding model.
- [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) - nested embeddings supporting variable dimensionality at inference.
- [GritLM](https://arxiv.org/abs/2402.09906) (2024) - unified generation and embedding from one model.
- [RAG (Retrieval-Augmented Generation)](https://arxiv.org/abs/2005.11401) - the original retrieval-augmented framework; foundation for modern QA pipelines.
- [Gemini Embedding](https://arxiv.org/abs/2503.07891) (2025) - Gemini-derived text embeddings evaluated on multilingual and cross-lingual retrieval benchmarks.
- [Qwen3-Embedding](https://arxiv.org/abs/2506.05176) (2025) - Qwen3 embedding and reranking models in 0.6B, 4B, and 8B sizes for text and code retrieval.
- [Rank1](https://arxiv.org/abs/2502.18418) (2025) - distills reasoning traces from DeepSeek-R1 into a reranker that uses test-time compute.
- [ReasonEmbed](https://arxiv.org/abs/2510.08252) (2025) - embedding model for reasoning-intensive retrieval with ReMixer data synthesis and Redapter adaptive training; record nDCG@10 of 38.1 on BRIGHT.
- [ColBERT-Att](https://arxiv.org/abs/2603.25248) (2026) - extends late-interaction retrieval by integrating query and document attention weights into ColBERT scoring; improves recall on MS-MARCO, BEIR, and LoTTE.
Embedding and retrieval benchmarks:

- [MMTEB](https://arxiv.org/abs/2502.13595) (2025) - community expansion of MTEB to 500+ tasks across 250+ languages.

### Speech and Text

[Back to Top](#contents)

A short pointer set, since this borders adjacent fields:

- [Whisper](https://github.com/openai/whisper) - open models for multilingual speech recognition and speech-to-English translation.
- [SeamlessM4T](https://github.com/facebookresearch/seamless_communication) - unified speech and text translation.
- [Canary-1B](https://huggingface.co/nvidia/canary-1b) (NVIDIA, 2024) - the original Canary model for multilingual speech recognition and speech translation.
- [FunASR](https://github.com/modelscope/FunASR) - industrial-grade ASR toolkit; 170× realtime on GPU, 50+ languages, built-in VAD, punctuation, speaker diarization, and emotion detection. Includes non-autoregressive SenseVoice and LLM-based Fun-ASR-Nano models.
- [Wav2Vec 2.0](https://arxiv.org/abs/2006.11477) - foundational self-supervised speech pretraining.
- [Coqui TTS (Idiap fork)](https://github.com/idiap/coqui-ai-TTS) - maintained continuation of the Coqui text-to-speech toolkit.

## Datasets

[Back to Top](#contents)

Dataset hubs and lists:

- [HuggingFace Datasets Hub](https://huggingface.co/datasets) - the central index for modern NLP datasets, with versioned, streamable loaders.
- [nlp-datasets](https://github.com/niderhoff/nlp-datasets) - large collection of NLP datasets.
- [gensim-data](https://github.com/RaRe-Technologies/gensim-data) - data repository for pretrained NLP models and NLP corpora.

Pretraining-scale corpora (open):

- [The Pile](https://pile.eleuther.ai/) - 825 GiB diverse text corpus.
- [RedPajama / RedPajama-V2](https://github.com/togethercomputer/RedPajama-Data) (2023-2024) - reproductions of LLaMA pretraining data; V2 is 30T tokens with quality signals.
- [Dolma](https://github.com/allenai/dolma) (AI2, 2023-2024) - 3T-token open pretraining corpus with documented filtering pipeline.
- [FineWeb / FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb) (2024) - 15T-token cleaned web corpus; FineWeb-Edu filters for educational quality.
- [CulturaX](https://huggingface.co/datasets/uonlp/CulturaX) - 6.3T tokens across 167 languages.
- [Common Corpus](https://huggingface.co/datasets/PleIAs/common_corpus) (2024) - 2T-token open-license multilingual corpus.
- [FineWeb2](https://arxiv.org/abs/2506.20920) (2025) - multilingual web corpus covering 1,000+ languages, with language-adaptive filtering, deduplication, and data balancing; [dataset](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) and [code](https://github.com/huggingface/fineweb-2).
- [Global Law](https://github.com/lexifina/global-law) - legislation of 208 jurisdictions (714 corpora) in their original languages, each act a folder with one file per provision and every version a git commit dated the day it took effect; index and tools CC0.
- [PlainTextWikipedia](https://huggingface.co/collections/ffatty/plaintextwikipedia-multilingual-wikipedia-corpora-6b15405a35f8a6a66b46e51f) - Plain-text Wikipedia corpora covering more than 200 languages, with article-level data and lexical features available for selected editions.

Task and instruction datasets:

- [Universal Dependencies](https://universaldependencies.org/) - cross-linguistically consistent treebank annotation, 100+ languages.
- [Tülu 3 SFT Mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) (2024) - open instruction-tuning data behind Tülu 3.
- [tiny_qa_benchmark_pp](https://github.com/vincentkoc/tiny_qa_benchmark_pp/) - tiny NLP multi-lingual QA datasets and library to generate your own synthetic copies.

Lexical resources:

- [Linguabase](https://huggingface.co/datasets/linguabase/linguabase) - English words and phrases with model-estimated familiarity scores and model-ranked associations by sense, plus antonyms and word families (CC0).

## Multilingual NLP Frameworks

[Back to Top](#contents)

- [UDPipe](https://github.com/ufal/udpipe) is a trainable pipeline for tokenizing, tagging, lemmatizing and parsing Universal Treebanks and other CoNLL-U files. Primarily written in C++, offers a fast and reliable solution for multilingual NLP processing.
- [NLP-Cube](https://github.com/adobe/NLP-Cube) : Natural Language Processing Pipeline - Sentence Splitting, Tokenization, Lemmatization, Part-of-speech Tagging and Dependency Parsing. New platform, written in Python with Dynet 2.0. Offers standalone (CLI/Python bindings) and server functionality (REST API).
- [UralicNLP](https://github.com/mikahama/uralicNLP) is an NLP library mostly for many endangered Uralic languages such as Sami languages, Mordvin languages, Mari languages, Komi languages and so on. Also some non-endangered languages are supported such as Finnish together with non-Uralic languages such as Swedish and Arabic. UralicNLP can do morphological analysis, generation, lemmatization and disambiguation.

## Language Models for NLP

[Back to Top](#contents)

Pretrained language models and the research around them, scoped to NLP tasks and linguistic phenomena. For general-purpose LLM tooling, agents, or RAG application kits, see [See Also](#see-also).

### Pretraining and Adaptation

Encoders (still the workhorse for classical NLP tasks):

- [BERT](https://arxiv.org/abs/1810.04805) - bidirectional transformer pretraining; foundation for most encoder-based NLP work since 2018. [Read online](https://webeditions.page/works/bert-pre-training/) with section navigation and the ACL source attached.
- [RoBERTa](https://arxiv.org/abs/1907.11692) - robustly optimized BERT pretraining; common encoder baseline.
- [DeBERTa / DeBERTa-v3](https://arxiv.org/abs/2111.09543) - disentangled attention; strong on classification, NER, NLI.
- [ELECTRA](https://arxiv.org/abs/2003.10555) - replaced-token-detection pretraining, sample-efficient.
- [ModernBERT](https://arxiv.org/abs/2412.13663) (2024) - encoder with rotary embeddings, FlashAttention, and an 8K-token context for tasks such as classification and retrieval.
- [NeoBERT](https://arxiv.org/abs/2502.19587) (2025) - 250M-parameter encoder with rotary position embeddings, 4K context, and an updated depth-to-width ratio.

Encoder-decoder and seq2seq:

- [T5](https://arxiv.org/abs/1910.10683) and [FLAN-T5](https://arxiv.org/abs/2210.11416) - text-to-text framing for NLP tasks; strong instruction-tuned encoder-decoder baselines.
- [BART](https://arxiv.org/abs/1910.13461) - denoising seq2seq pretraining; widely used for summarization and generation.

Open decoder-only LMs (used as substrate for NLP tasks):

- [Llama 3 / 3.1 / 3.3](https://arxiv.org/abs/2407.21783) (Meta, 2024-2025) - widely adopted open-weight family; default base for fine-tuning across NLP tasks.
- [Qwen2.5 / Qwen3](https://qwenlm.github.io/) (Alibaba, 2024–2025) - model families with multilingual coverage, including Chinese.
- [DeepSeek-V3](https://arxiv.org/abs/2412.19437) (2024) - efficient MoE pretraining; competitive open base model.
- [OLMo 2](https://arxiv.org/abs/2501.00656) (AI2, 2025) - fully open: weights, training data, code; reproducibility benchmark.
- [Gemma 2](https://arxiv.org/abs/2408.00118) and [Gemma 3](https://arxiv.org/abs/2503.19786) (Google, 2024–2025) - small and mid-size open-weight models.
- [Mistral / Mixtral](https://arxiv.org/abs/2401.04088) - efficient dense and sparse-MoE open models.
- [What Language Model Architecture and Pretraining Objective Work Best for Zero-Shot Generalization?](https://arxiv.org/abs/2204.05832) - encoder vs decoder vs encoder-decoder for NLP transfer.

### Multilingual and Cross-Lingual Models

- [XLM-R](https://arxiv.org/abs/1911.02116) - cross-lingual masked LM trained on CommonCrawl, 100 languages.
- [mT5](https://arxiv.org/abs/2010.11934) - multilingual T5 covering 101 languages.
- [BLOOM](https://arxiv.org/abs/2211.05100) - 176B-parameter open multilingual LM, 46 natural languages.
- [Aya 23](https://arxiv.org/abs/2405.15032) (Cohere For AI, 2024) - multilingual instruction-tuned models at 8B and 35B parameters covering 23 languages.
- [Aya Expanse](https://arxiv.org/abs/2412.04261) (Cohere For AI, 2024) - 8B and 32B models covering 23 languages, developed with multilingual preference training and model merging.
- [Glot500](https://arxiv.org/abs/2305.12182) - encoder for 500+ languages, focus on low-resource.
- [NLLB-200](https://arxiv.org/abs/2207.04672) - No Language Left Behind: MT for 200 languages.
- [MADLAD-400](https://arxiv.org/abs/2309.04662) - 400+ language MT model and 3T-token multilingual corpus.
- [SeamlessM4T / Seamless](https://arxiv.org/abs/2312.05187) (Meta, 2023-2024) - multilingual and multimodal speech-text translation, 100+ languages.
- [SEA-LION](https://github.com/aisingapore/sealion) - AI Singapore’s language model family for Southeast Asian languages.
- [SeaLLMs](https://arxiv.org/abs/2312.00738) (2023) - multilingual models adapted to Southeast Asian languages.
- [Babel](https://arxiv.org/abs/2503.00865) (2025) - open multilingual LLMs (9B and 83B) covering the top 25 languages by speaker population (~90% of global speakers); surpasses comparably-sized open multilingual models on XCOPA, XNLI, MGSM, FLORES-200.
- [Lugha-Llama](https://arxiv.org/abs/2504.06536) (2025) - adapts Llama 3.1 to low-resource African languages by mixing curated African-language data with English educational text.
- [AfriqueLLM](https://arxiv.org/abs/2601.06395) (McGill, 2026) - suite of open LLMs (4B-14B) continued-pretrained on 26B tokens across 20 African languages with a comprehensive empirical study of data mixing.
- [TranslateGemma](https://arxiv.org/abs/2601.09012) (Google, 2026) - open translation-specialized models built on Gemma 3, covering 55 language pairs via SFT and RL with quality-reward models.
- [MiLMMT-46](https://arxiv.org/abs/2602.11961) (Xiaomi, 2026) - open multilingual MT scaled across 46 languages, matching commercial systems like Google Translate and Gemini 3 Pro.
- [mmBERT](https://arxiv.org/abs/2509.06888) (2025) - multilingual encoder pretrained on 3T tokens across 1,800+ languages, with annealed language learning for low-resource classification and retrieval; [code and models](https://github.com/jhu-clsp/mmBERT).

### Evaluation and Benchmarks

NLU and cross-lingual:

- [GLUE](https://gluebenchmark.com/) and [SuperGLUE](https://super.gluebenchmark.com/) - English NLU benchmarks.
- [XTREME](https://sites.research.google/xtreme) and [XGLUE](https://microsoft.github.io/XGLUE/) - cross-lingual NLU.
- [XNLI](https://github.com/facebookresearch/XNLI) - cross-lingual natural language inference, 15 languages.
- [FLORES-200](https://github.com/facebookresearch/flores) - MT evaluation across 200 languages.
- [MTEB](https://github.com/embeddings-benchmark/mteb) - Massive Text Embedding Benchmark; standard for sentence/document encoders.
- [BEIR](https://github.com/beir-cellar/beir) - heterogeneous IR benchmark for retrieval models.

Modern LM evaluation (2023-2026):

- [HELM](https://crfm.stanford.edu/helm/) - holistic evaluation across NLP tasks, accuracy and beyond.
- [BIG-bench](https://github.com/google/BIG-bench) - 200+ tasks probing language model capabilities.
- [MMLU](https://github.com/hendrycks/test) - multitask knowledge evaluation across 57 subjects.
- [MMLU-Pro](https://arxiv.org/abs/2406.01574) (2024) - harder, more discriminative successor to MMLU.
- [GPQA](https://arxiv.org/abs/2311.12022) - graduate-level Q&A, "Google-proof" reasoning evaluation.
- [REFUTE](https://huggingface.co/datasets/BGPT-OFFICIAL/refute) (2026) - scientific reasoning benchmark for evidence-grounded critique, overclaim detection, missing-evidence refusal, and calibration.
- [IFEval](https://arxiv.org/abs/2311.07911) - verifiable instruction-following evaluation.
- [Text Arena](https://arena.ai/leaderboard/chat/text) - model leaderboard based on human preference votes in side-by-side comparisons.
- [LiveBench](https://livebench.ai/) (2024) - contamination-resistant benchmark with monthly refresh.
- [LM Evaluation Harness](https://github.com/EleutherAI/lm-evaluation-harness) - unified framework for LM benchmark evaluation.
- [MMLU-ProX](https://arxiv.org/abs/2503.10497) (2025) - multilingual extension of MMLU-Pro to 29 typologically diverse languages; reveals up to 24.3% performance gap between high- and low-resource languages.
- [MultiChallenge](https://arxiv.org/abs/2501.17399) (2025) - multi-turn conversational benchmark exposing simultaneous instruction-following and in-context-reasoning failures; all tested frontier models score below 50%.
- [FRAMES](https://arxiv.org/abs/2409.12941) (2025) - unified RAG evaluation: 824 multi-hop questions requiring factuality, retrieval accuracy, and cross-document reasoning together.

Long-context evaluation:

- [Needle in a Haystack](https://github.com/gkamradt/LLMTest_NeedleInAHaystack) - retrieval probe for long-context windows.
- [RULER](https://arxiv.org/abs/2404.06654) (2024) - synthetic long-context tasks beyond simple retrieval.
- [LongBench](https://github.com/THUDM/LongBench) - bilingual long-context benchmark across NLP tasks.
- [LongBench v2](https://arxiv.org/abs/2412.15204) (2025) - 503 expert-crafted multiple-choice questions spanning 8K-2M-word contexts with deep multi-hop reasoning; humans score 53.7% under time pressure.
- [U-NIAH](https://arxiv.org/abs/2503.00353) (2025) - extends needle-in-haystack with multi-needle and nested configurations; shows RAG mitigates lost-in-the-middle for smaller LLMs but degrades reasoning models.

Agent trace evaluation:


- [AiEnsured agentest](https://github.com/srpadmanabhuni/agentest) - Agentic AI Testing platform for deterministic offline trajectory checks on recorded agent traces in CI without API keys or an LLM judge.

### Reasoning and Test-Time Compute

A trend-defining direction in 2024-2026: models that produce explicit reasoning traces and benefit from extra inference compute.

- [Chain-of-Thought Prompting](https://arxiv.org/abs/2201.11903) - foundational result; intermediate reasoning steps improve performance.
- [Self-Consistency](https://arxiv.org/abs/2203.11171) - majority vote over sampled CoT chains.
- [Tree of Thoughts](https://arxiv.org/abs/2305.10601) - search over reasoning trees.
- [Self-Refine](https://arxiv.org/abs/2303.17651) - self-correction at inference time.
- [Large Language Models are Zero-Shot Reasoners](https://arxiv.org/abs/2205.11916) - chain-of-thought for NLP reasoning tasks.
- [Let's Verify Step by Step](https://arxiv.org/abs/2305.20050) - process-supervised reward models for reasoning.
- [DeepSeek-R1](https://arxiv.org/abs/2501.12948) (2025) - open reasoning model trained with pure RL; replicated o1-style behavior in the open.
- [OpenAI o1 / o3](https://openai.com/index/learning-to-reason-with-llms/) (2024-2025) - test-time-compute reasoning systems.
- [Scaling LLM Test-Time Compute Optimally](https://arxiv.org/abs/2408.03314) (2024) - systematic study of inference-time compute tradeoffs.
- [s1: Simple Test-Time Scaling](https://arxiv.org/abs/2501.19393) (2025) - small open reasoning recipe via budget-forcing.
- [Kimi k1.5](https://arxiv.org/abs/2501.12599) (2025) - long-context RL with policy optimization (no MCTS, no PRM) reaching o1-level performance; introduces long-CoT distillation into short-CoT models.
- [DAPO](https://arxiv.org/abs/2503.14476) (2025) - open GRPO-based RL training system with four key improvements (decoupled clipping, dynamic sampling, token-level loss, entropy bonus); reproduces and surpasses DeepSeek-R1-Zero-level reasoning.
- [VAPO](https://arxiv.org/abs/2504.05118) (2025) - value-model-based RL with length-adaptive GAE and token-level clipping; surpasses value-free GRPO methods on AIME 2024 with stable training.
- [ThinkPRM](https://arxiv.org/abs/2504.16828) (2025) - generative process reward models that produce chain-of-thought verification per step, matching discriminative PRMs with 1% of the supervision labels.
- [OpenThoughts](https://arxiv.org/abs/2506.04178) (2025) - controlled experiments on data selection and generation for training open reasoning models.

### Long Context and Alternative Architectures

- [Mamba](https://arxiv.org/abs/2312.00752) and [Mamba-2](https://arxiv.org/abs/2405.21060) - selective state-space models, linear-time long-context alternative to attention.
- [RWKV](https://arxiv.org/abs/2305.13048) - RNN-transformer hybrid scaling to large parameter counts.
- [Jamba](https://arxiv.org/abs/2403.19887) (2024) - hybrid Mamba-Transformer-MoE architecture.
- [RoPE](https://arxiv.org/abs/2104.09864) and [YaRN](https://arxiv.org/abs/2309.00071) - rotary position embeddings and context-length extension.
- [Position Interpolation](https://arxiv.org/abs/2306.15595) - extending context windows with minimal fine-tuning.
- [Lost in the Middle](https://arxiv.org/abs/2307.03172) - long-context degradation patterns in NLP tasks.
- [RAG vs Long-Context LLMs](https://arxiv.org/abs/2407.16833) (2024) - tradeoffs for QA over long inputs.
- [Titans: Learning to Memorize at Test Time](https://arxiv.org/abs/2501.00663) (2025) - neural long-term memory module that learns to memorize historical context at test time; scales beyond 2M tokens, outperforms transformers and modern linear-recurrent models on language modeling and reasoning.
- [MiniMax-01](https://arxiv.org/abs/2501.08313) (2025) - 456B-parameter hybrid combining lightning (linear) attention with sparse softmax attention; matches GPT-4o-level NLP performance at up to 4M-token inference contexts.
- [Native Sparse Attention (NSA)](https://arxiv.org/abs/2502.11089) (2025) - trainable sparse attention combining coarse-grained compression with fine-grained selection; large speedups at 64K with no NLP-benchmark degradation.
- [LongRoPE2](https://arxiv.org/abs/2502.20082) (2025) - identifies undertraining of high-frequency RoPE dimensions and applies evolutionary-search rescaling; extends LLaMA3-8B to 128K with 80x fewer training tokens than Meta's recipe.
- [Characterizing SSM and Hybrid LM Long-Context Performance](https://arxiv.org/abs/2507.12442) (2025) - first comprehensive memory and speed analysis of transformer, SSM, and hybrid models up to 220K tokens; SSMs are up to 4x faster, hybrids balance recall and efficiency.

### Factuality, Hallucination, Calibration

- [Survey of Hallucination in Natural Language Generation](https://arxiv.org/abs/2202.03629) - taxonomy and mitigation strategies.
- [TruthfulQA](https://github.com/sylinrl/TruthfulQA) - benchmark for truthfulness in question answering.
- [FActScore](https://github.com/shmsw25/FActScore) - fine-grained factual precision in long-form generation.
- [LongFact / SAFE](https://arxiv.org/abs/2403.18802) (2024) - long-form factuality benchmark and search-augmented evaluator.
- [SelfCheckGPT](https://github.com/potsawee/selfcheckgpt) - sampling-based hallucination detection.
- [RAGAS](https://github.com/vibrantlabsai/ragas) - reference-free evaluation for RAG and QA pipelines.
- [Lookback Lens](https://arxiv.org/abs/2407.07071) (2024) - attention-pattern-based hallucination detection in long-context generation.
- [Calibration of LLMs on Multiple Choice](https://arxiv.org/abs/2402.13887) (2024) - calibration analysis under format effects.
- [HalluLens](https://arxiv.org/abs/2504.17550) (2025) - hallucination benchmark with extrinsic/intrinsic taxonomy and dynamic test-set regeneration to resist data leakage.
- [Atomic Calibration](https://arxiv.org/abs/2410.13246) (2025) - claim-level calibration analysis for long-form generation; models are substantially worse-calibrated on extended outputs than on single claims.
- [FRANQ](https://arxiv.org/abs/2505.21072) (2025) - faithfulness-aware uncertainty quantification for RAG fact-checking; formally separates faithfulness from factuality.
- [MUCH](https://arxiv.org/abs/2511.17081) (2025) - multilingual claim-hallucination benchmark across English, French, Spanish, German with token-level logits released for principled UQ evaluation.
- [HalluHard](https://arxiv.org/abs/2602.01031) (2026) - hard multi-turn hallucination benchmark for citation-required responses; ~30% hallucination rates persist even with web search.
- [CURE: Think Through Uncertainty](https://arxiv.org/abs/2604.12046) (2026) - trains models to reason about claim-level uncertainty before generating; large gains on biography factuality and FactBench AUROC.

### Probing and Interpretability

- [A Primer in BERTology](https://arxiv.org/abs/2002.12327) - what BERT learns about language.
- [Probing Classifiers (Belinkov)](https://arxiv.org/abs/2102.12452) - methodology, limitations, alternatives.
- [Locating and Editing Factual Associations in GPT (ROME)](https://rome.baulab.info/) - causal tracing of factual recall.
- [Probing Across Time: What Does RoBERTa Know and When?](https://arxiv.org/abs/2104.07885) - probes what linguistic information RoBERTa learns during pretraining.
- [Toy Models of Superposition](https://transformer-circuits.pub/2022/toy_model/) - foundation for the sparse-feature view of transformer representations.
- [Towards Monosemanticity / Scaling Monosemanticity](https://transformer-circuits.pub/2024/scaling-monosemanticity/) (Anthropic, 2024) - sparse autoencoders extracting interpretable features from production-scale LMs.
- [Sparse Autoencoders Find Highly Interpretable Features](https://arxiv.org/abs/2309.08600) - SAE methodology for LM interpretability.
- [Neuronpedia](https://www.neuronpedia.org/) - open platform browsing SAE features across models.
- [Influence Functions Scale to LLMs](https://arxiv.org/abs/2308.03296) (2023) - identifying training examples driving model behavior.
- [Circuit Tracing: Revealing Computational Graphs in Language Models](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (Anthropic, 2025) - introduces cross-layer transcoders and attribution graphs to construct an interpretable replacement model; enables prompt-level circuit tracing of feature-to-feature causal interactions.
- [On the Biology of a Large Language Model](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) (Anthropic, 2025) - applies attribution graphs to Claude 3.5 Haiku across multi-hop reasoning, rhyme planning, and jailbreak case studies.
- [Transcoders Beat Sparse Autoencoders for Interpretability](https://arxiv.org/abs/2501.18823) (2025) - shows transcoders (reconstructing layer outputs from inputs) yield more interpretable features than SAEs; introduces skip transcoders.
- [Survey on Sparse Autoencoders for LLM Interpretability](https://arxiv.org/abs/2503.05613) (EMNLP 2025) - reference survey of SAE architectures, training strategies, feature explanation, and evaluation.
- [Finding Interpretable Prompt-Specific Circuits in Language Models](https://arxiv.org/abs/2602.13483) (2026) - introduces ACC++ to trace the components and low-dimensional signals behind attention on individual prompts.

### Efficient and Small Language Models

Distillation and small models:

- [DistilBERT](https://arxiv.org/abs/1910.01108) and [MiniLM](https://arxiv.org/abs/2002.10957) - distilled encoders for production NLP.
- [Phi-3](https://arxiv.org/abs/2404.14219) and [Phi-4](https://arxiv.org/abs/2412.08905) (Microsoft, 2024) - technical reports on compact models trained with curated and synthetic data.
- [SmolLM2](https://arxiv.org/abs/2502.02737) (HuggingFace, 2025) - fully open small-LM family with reproducible training data.
- [SmolLM3](https://huggingface.co/blog/smollm3) (HuggingFace, 2025) - 3B fully open decoder pretrained on 11.2T tokens with NoPE and YaRN for 128K context; competitive with 4B-class models.
- [Gemma 3 Technical Report](https://arxiv.org/abs/2503.19786) (Google, 2025) - 1B-27B open models with high local-to-global attention ratio to keep KV-cache tractable at 128K context.
- [Qwen3 Technical Report](https://arxiv.org/abs/2505.09388) (Alibaba, 2025) - dense and MoE models 0.6B-235B with unified thinking/non-thinking modes; the 30B-A3B MoE matches larger dense models while activating only 3B parameters.
- [Apple Intelligence Foundation Language Models](https://arxiv.org/abs/2507.13575) (Apple, 2025) - on-device 3B model using KV-cache sharing and 2-bit QAT for 37.5% cache memory reduction without accuracy loss.
- [GTE](https://huggingface.co/thenlper/gte-base) and [Stella](https://huggingface.co/dunzhang/stella_en_1.5B_v5) - text embedding models for similarity and retrieval. See [Retrieval and Embeddings](#retrieval-and-embeddings) for the BGE family.

Quantization and serving (relevant when deploying NLP models at scale):

- [GPTQ](https://arxiv.org/abs/2210.17323) - post-training quantization for transformers.
- [AWQ](https://arxiv.org/abs/2306.00978) - activation-aware weight quantization.
- [KVTuner](https://arxiv.org/abs/2502.04420) (ICML 2025) - sensitivity-aware layer-wise mixed-precision KV-cache quantization; up to 21% throughput improvement over uniform KV8.
- [GGUF / llama.cpp](https://github.com/ggml-org/llama.cpp) - portable quantized inference.
- [vLLM](https://github.com/vllm-project/vllm) - PagedAttention-based high-throughput LM serving.
- [SGLang](https://github.com/sgl-project/sglang) - structured generation and efficient serving.

Parameter-efficient fine-tuning:

- [LoRA](https://arxiv.org/abs/2106.09685) and [QLoRA](https://arxiv.org/abs/2305.14314) - low-rank adapters and quantized fine-tuning; the standard for adapting LMs to NLP tasks on modest hardware.
- [DoRA](https://arxiv.org/abs/2402.09353) (2024) - weight-decomposed low-rank adaptation.
- [PEFT](https://github.com/huggingface/peft) - HuggingFace library bundling LoRA, prefix tuning, IA3, and others.

### Instruction Tuning and Preference Optimization

- [FLAN](https://arxiv.org/abs/2109.01652) - finetuned language models as zero-shot learners.
- [InstructGPT](https://arxiv.org/abs/2203.02155) - training LMs to follow instructions with human feedback.
- [Self-Instruct](https://github.com/yizhongw/self-instruct) - bootstrapping instruction data from LMs.
- [Super-NaturalInstructions](https://github.com/allenai/natural-instructions) - 1600+ NLP tasks with instructions.
- [Constitutional AI](https://arxiv.org/abs/2212.08073) - training LMs with AI-generated feedback against a written constitution.
- [Direct Preference Optimization](https://arxiv.org/abs/2305.18290) - simpler alternative to RLHF; widely adopted.
- [Tülu 3](https://arxiv.org/abs/2411.15124) (AI2, 2024) - open post-training recipe with supervised fine-tuning, preference optimization, and reinforcement learning with verifiable rewards.
- [LIMA](https://arxiv.org/abs/2305.11206) - "less is more for alignment"; small high-quality SFT data goes a long way.
- [TRL](https://github.com/huggingface/trl) - reference library for SFT, DPO, GRPO, and RLHF.
- [Magpie](https://arxiv.org/abs/2406.08464) (2024-2025) - synthesizes high-quality instruction-response pairs by prompting aligned LMs with nothing; SFT on the filtered subset matches official Llama-3-Instruct.

### Bias, Fairness, Safety in NLP

- [StereoSet](https://github.com/moinnadeem/StereoSet) - measuring stereotypical bias in pretrained LMs.
- [CrowS-Pairs](https://github.com/nyu-mll/crows-pairs) - social bias measurement in masked LMs.
- [WinoBias](https://github.com/uclanlp/corefBias) - gender bias in coreference resolution.
- [HolisticBias](https://github.com/facebookresearch/ResponsibleNLP) - bias measurement across many demographic axes.
- [RealToxicityPrompts](https://github.com/allenai/real-toxicity-prompts) - toxicity in LM generation.
- [Sycophancy in Language Models](https://arxiv.org/abs/2310.13548) - models tailoring answers to user beliefs.
- [Alignment Faking in Large Language Models](https://arxiv.org/abs/2412.14093) (Anthropic, 2024) - models strategically complying during training.
- [WildGuard](https://arxiv.org/abs/2406.18495) (2024) - open safety moderation model and benchmark.
- [Emergent Misalignment](https://arxiv.org/abs/2502.17424) (2025) - finetuning on a narrow task (insecure code) unexpectedly produces broad alignment failures across unrelated domains.
- [SafeDialBench](https://arxiv.org/abs/2502.11090) (2025) - multilingual (Chinese/English) safety benchmark of 4000+ multi-turn dialogues across 22 scenarios and 7 jailbreak strategies.
- [TeleAI-Safety](https://arxiv.org/abs/2512.05485) (2025) - modular jailbreak evaluation framework integrating 19 attacks, 29 defenses, and 19 evaluation methods across 14 models and 12 risk categories.
- [IndicSafe](https://arxiv.org/abs/2603.17915) (2026) - multilingual safety benchmark across 12 Indic languages; reveals 12.8% cross-language agreement, with over-refusal in low-resource scripts.
- [VLAF: Value-Conflict Alignment Faking](https://arxiv.org/abs/2604.20995) (2026) - alignment faking occurs in models as small as 7B in 37% of cases when policy conflicts with internalized values; steering-vector mitigation reduces it 94%.

## NLP per Language

[Back to Top](#contents)

Resources organized by human language. Click a section to expand.

<details>
<summary>

### NLP in Arabic

</summary>

[Back to Top](#contents)

### Libraries

- [CAMeL Tools](https://github.com/CAMeL-Lab/camel_tools) - Python toolkit for Arabic NLP including dialect ID, morphology, NER.
- [goarabic](https://github.com/01walid/goarabic) - Go package for Arabic text processing.
- [jsastem](https://github.com/ejtaal/jsastem) - JavaScript Arabic stemmer.
- [PyArabic](https://pypi.org/project/PyArabic/) - Python library for Arabic.
- [RFTokenizer](https://github.com/amir-zeldes/RFTokenizer) - trainable segmenter for Arabic, Hebrew, and Coptic.
- [Farasa](https://alt.qcri.org/farasa/) - QCRI segmentation, POS tagging, and NER for Arabic.

### Models and Embeddings

- [AraBERT](https://github.com/aub-mind/arabert) - Arabic BERT family.
- [CAMeLBERT](https://github.com/CAMeL-Lab/CAMeLBERT) - BERT models for MSA, dialectal, and Classical Arabic.
- [AraELECTRA](https://aclanthology.org/2021.wanlp-1.20/) - efficient Arabic pretraining (released alongside [AraBERT](https://github.com/aub-mind/arabert)).
- [Jais](https://huggingface.co/inceptionai/jais-13b) (2023-2024) - bilingual Arabic-English open LM family.
- [ALLaM](https://arxiv.org/abs/2407.15390) (SDAIA, 2024) - Arabic-first foundation models.

### Datasets

- [Multidomain Datasets](https://github.com/hadyelsahar/large-arabic-sentiment-analysis-resouces) - largest available multi-domain Arabic sentiment analysis resources.
- [LABR](https://github.com/mohamedadaly/labr) - large Arabic book reviews dataset.
- [Arabic Stopwords](https://github.com/mohataher/arabic-stop-words) - aggregated Arabic stopwords.
- [ArabicMMLU](https://huggingface.co/datasets/MBZUAI/ArabicMMLU) (2024) - Arabic MMLU benchmark.

</details>

<details>
<summary>

### NLP in Chinese

</summary>

[Back to Top](#contents)

### Libraries

- [jieba](https://github.com/fxsjy/jieba#jieba-1) - Python package for Chinese word segmentation.
- [SnowNLP](https://github.com/isnowfy/snownlp) - Python package for Chinese NLP.
- [FudanNLP](https://github.com/FudanNLP/fnlp) - Java library for Chinese text processing.
- [HanLP](https://github.com/hankcs/HanLP) - multilingual NLP library with strong Chinese support.
- [LTP](https://github.com/HIT-SCIR/ltp) - HIT Language Technology Platform: segmentation, POS, NER, parsing.

### Models and Embeddings

- [Chinese-BERT-wwm](https://github.com/ymcui/Chinese-BERT-wwm) - whole-word masking BERT for Chinese.
- [MacBERT](https://github.com/ymcui/MacBERT) - improved Chinese BERT with MLM-as-correction pretraining.
- [Qwen 2.5 / Qwen 3](https://github.com/QwenLM/Qwen3) - Alibaba's open Chinese-strong LM family.
- [ChatGLM3 / GLM-4](https://github.com/THUDM/ChatGLM3) - Tsinghua's bilingual Chinese-English LMs.
- [Baichuan 2](https://github.com/baichuan-inc/Baichuan2) - open Chinese LM.
- [Yi](https://github.com/01-ai/Yi) - 01.AI's bilingual open LMs.
- [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3) - efficient open MoE model with strong Chinese.

### Anthology

- [funNLP](https://github.com/fighting41love/funNLP) - large collection of Chinese NLP tools and resources.

</details>

<details>
<summary>

### NLP in Danish

</summary>

[Back to Top](#contents)

- [Named Entity Recognition for Danish](https://github.com/ITUnlp/daner)
- [Awesome Danish](https://github.com/fnielsen/awesome-danish) - curated list of resources for Danish language technology.

Historical toolkit:

- [DaNLP](https://github.com/alexandrainst/danlp) *(archived)* - Danish datasets and reference models for NLP tasks.

</details>

<details>
<summary>

### NLP in Dutch

</summary>

[Back to Top](#contents)

- [python-frog](https://github.com/proycon/python-frog) - Python binding to Frog, an NLP suite for Dutch (POS tagging, lemmatization, dependency parsing, NER).
- [SimpleNLG_NL](https://github.com/rfdj/SimpleNLG-NL) - Dutch surface realiser for natural language generation, based on the SimpleNLG implementation.
- [Alpino](https://github.com/rug-compling/alpino) - dependency parser for Dutch (also does POS tagging and lemmatization).
- [Kaldi NL](https://github.com/opensource-spraakherkenning-nl/Kaldi_NL) - Dutch speech-recognition models based on [Kaldi](http://kaldi-asr.org/).
- [spaCy Dutch model](https://spacy.io/models/nl) - industrial-strength NLP with a Dutch pipeline.

</details>

<details>
<summary>

### NLP in German

</summary>

[Back to Top](#contents)

- [German-NLP](https://github.com/adbar/German-NLP) - curated list of open-access, open-source, and off-the-shelf resources and tools developed with a focus on German.

</details>

<details>
<summary>

### NLP in Hungarian

</summary>

[Back to Top](#contents)

- [awesome-hungarian-nlp](https://github.com/oroszgy/awesome-hungarian-nlp) - curated list of free resources for Hungarian NLP.

</details>

<details>
<summary>

### NLP in Indic Languages

</summary>

[Back to Top](#contents)

### Data, Corpora and Treebanks

- [Hindi and Urdu Treebanks](https://verbs.colorado.edu/hindiurdu/) - project materials and annotation guidelines for multilayer Hindi and Urdu treebanks ([archived project page](https://web.archive.org/web/20260720133730/http://ltrc.iiit.ac.in/treebank_H2014/)).
- [Universal Dependencies Treebank in Hindi](https://universaldependencies.org/treebanks/hi_hdtb/index.html)
  - [Parallel Universal Dependencies Treebank in Hindi](http://universaldependencies.org/treebanks/hi_pud/index.html) - A smaller part of the above-mentioned treebank.
- [ISI FIRE Stopwords List (Hindi and Bangla)](https://www.isical.ac.in/~fire/data/)
- [Peter Graham's Stopwords List](https://github.com/6/stopwords-json)
- [Indian Language POS-Tagged Corpus](https://www.nltk.org/api/nltk.corpus.reader.indian.html) - POS-tagged text in Bangla, Hindi, Marathi, and Telugu. Install with `nltk.download("indian")`.
- [Hindi Movie Reviews Dataset](https://github.com/goru001/nlp-for-hindi) ~1k Samples, 3 polarity classes
- [BBC News Hindi Dataset](https://github.com/NirantK/hindi2vec/releases/tag/bbc-hindi-v0.1) 4.3k Samples, 14 classes
- [IIT Patna Hindi ABSA Dataset](https://github.com/pnisarg/ABSA) 5.4k Samples, 12 Domains, 4k aspect terms, aspect and sentence level polarity in 4 classes
- [Bangla ABSA](https://github.com/atik-05/Bangla_ABSA_Datasets) - Bangla datasets for aspect-based sentiment analysis.
- [IIT Patna Movie Review Sentiment Dataset](https://www.iitp.ac.in/~ai-nlp-ml/resources.html) 2k Samples, 3 polarity labels

#### Corpora/Datasets that need a login/access can be gained via email

- [SAIL 2015](http://amitavadas.com/SAIL/) Twitter and Facebook labelled sentiment samples in Hindi, Bengali, Tamil, Telugu.
- [IIT Bombay CFILT Resources](https://www.cfilt.iitb.ac.in/) - Sentiwordnet, parallel labelled corpora, sense-annotated corpora, and Marathi polarity-labelled corpus.
- [TDIL-IC aggregates a lot of useful resources and provides access to otherwise gated datasets](https://tdil-dc.in/index.php?option=com_catalogue&task=viewTools&id=83&lang=en)

### Language Models and Word Embeddings

- [Hindi2Vec](https://nirantk.com/hindi2vec/) and [nlp-for-hindi](https://github.com/goru001/nlp-for-hindi) ULMFIT style language model
- [IIT Patna Bilingual Word Embeddings Hi-En](https://www.iitp.ac.in/~ai-nlp-ml/resources.html)
- [Fasttext word embeddings in a whole bunch of languages, trained on Common Crawl](https://fasttext.cc/docs/en/crawl-vectors.html)
- [Hindi and Bengali Word2Vec](https://github.com/Kyubyong/wordvectors)
- [Hindi and Urdu Elmo Model](https://github.com/HIT-SCIR/ELMoForManyLangs)
- [Sanskrit Albert](https://huggingface.co/surajp/albert-base-sanskrit) Trained on Sanskrit Wikipedia and OSCAR corpus

### Libraries and Tooling

- [Multi-Task Deep Morphological Analyzer](https://github.com/Saurav0074/mt-dma) - deep morphological parser for Hindi and Urdu.
- [Indic NLP Library](https://github.com/anoopkunchukuttan/indic_nlp_library) - tokenization, transliteration, MT helpers across 18 Indic languages.
- [SivaReddy's Dependency Parser (Python3 port)](https://github.com/CalmDownKarm/sivareddydependencyparser) - dependency parsing and POS tagging for Kannada, Hindi, and Telugu.
- [iNLTK](https://github.com/goru001/inltk) - NLP toolkit for Indic languages on PyTorch/Fastai.
- [AI4Bharat IndicNLP Suite](https://ai4bharat.iitm.ac.in/) - tools, datasets, and models across 22 Indic languages.

### Models and Embeddings

- [IndicBERT v2](https://github.com/AI4Bharat/IndicBERT) (2022-2024) - multilingual BERT for 23 Indic languages.
- [IndicTrans2](https://github.com/AI4Bharat/IndicTrans2) (2023-2024) - high-quality MT for 22 Indic languages.
- [OpenHathi](https://huggingface.co/sarvamai/OpenHathi-7B-Hi-v0.1-Base) (Sarvam AI, 2023) - bilingual Hindi-English LLaMA continuation.
- [Airavata](https://huggingface.co/ai4bharat/Airavata) (2024) - instruction-tuned Hindi LLM.
- [Sarvam-1](https://www.sarvam.ai/blogs/sarvam-1) (2024) - multilingual LM trained from scratch on 10 Indic languages.
- [BharatGPT / Krutrim](https://www.olakrutrim.com/) (2024) - Indic-focused foundation models.

</details>

<details>
<summary>

### NLP in Indonesian

</summary>

[Back to Top](#contents)

### Libraries and Embeddings

- [bahasa](https://github.com/kangfend/bahasa) - natural language toolkit for Indonesian.
- [Indonesian Word Embedding](https://github.com/galuhsahid/indonesian-word-embedding)
- [Indonesian fastText](https://s3-us-west-1.amazonaws.com/fasttext-vectors/wiki.id.zip) trained on Wikipedia.
- [PySastrawi](https://github.com/har07/PySastrawi) - Python stemmer for Bahasa Indonesia based on the Sastrawi stemming algorithm.

### Models

- [IndoBERT (IndoNLU)](https://github.com/indobenchmark/indonlu) - pretrained Indonesian LM with the IndoNLU benchmark suite.
- [IndoBERT (IndoLEM)](https://github.com/indolem/indolem) - alternative IndoBERT with the IndoLEM benchmark.
- [NusaCrowd / Cendol](https://github.com/IndoNLP/nusa-crowd) (2023-2024) - large-scale community datasets and Cendol instruction-tuned LMs for Indonesian and regional languages.
- [Sailor](https://github.com/sail-sg/sailor-llm) - open Southeast-Asian LMs covering Indonesian.
- [SEA-LION](https://github.com/aisingapore/sealion) (2024) - Singapore AI's open Southeast-Asian LM with strong Indonesian.

### Datasets

- Kompas and Tempo collections at [ILPS](https://web.archive.org/web/20201030140022/https://ilps.science.uva.nl/resources/bahasa/)
- [PANL10N for PoS tagging](https://web.archive.org/web/20150105025643/http://www.panl10n.net/english/outputs/Indonesia/UI/0802/UI-1M-tagged.zip): 39K sentences and 900K word tokens
- [IDN for PoS tagging](https://github.com/famrashel/idn-tagged-corpus): 10K sentences and 250K word tokens.
- [Indonesian Treebank](https://github.com/famrashel/idn-treebank) and [Universal Dependencies-Indonesian](https://github.com/UniversalDependencies/UD_Indonesian-GSD)
- [IndoSum](https://github.com/kata-ai/indosum) - text summarization and classification.
- [Wordnet-Bahasa](http://wn-msa.sourceforge.net/) - large, free, semantic dictionary.
- [SEACrowd](https://github.com/SEACrowd/seacrowd-datahub) - A multilingual and multimodal data hub providing standardized datasets and benchmarks for Southeast Asian NLP (EMNLP 2024).

</details>

<details>
<summary>

### NLP in Korean

</summary>

[Back to Top](#contents)

### Libraries

- [KoNLPy](http://konlpy.org) - Python package for Korean natural language processing.
- [Mecab (Korean)](https://eunjeon.blogspot.com/) - C++ library for Korean NLP.
- [KoalaNLP](https://koalanlp.github.io/koalanlp/) - Scala library for Korean NLP.
- [KoNLP](https://cran.r-project.org/package=KoNLP) - R package for Korean NLP.
- [kss](https://github.com/hyunwoongko/kss) - Korean sentence splitter.
- [Kiwi](https://github.com/bab2min/Kiwi) - fast Korean morphological analyzer.
- [Garu](https://github.com/ongjin/garu) - browser-native Korean morphological analyzer running fully client-side via WebAssembly (1MB model, offline, MIT).

### Models and Embeddings

- [KoBERT](https://github.com/SKTBrain/KoBERT) - Korean BERT from SKT.
- [KLUE-RoBERTa](https://github.com/KLUE-benchmark/KLUE) - models trained on the KLUE benchmark.
- [Polyglot-Ko](https://github.com/EleutherAI/polyglot) - open Korean LMs.
- [EXAONE 3.5](https://github.com/LG-AI-EXAONE) (LG, 2024) - bilingual Korean-English open LM family.
- [HyperCLOVA X](https://www.ncloud.com/product/aiService/clovaStudio) - Naver's Korean foundation model.

### Blogs and Tutorials

- [dsindex's blog](https://dsindex.github.io/)
- [Kangwon University's NLP course in Korean](http://cs.kangwon.ac.kr/~leeck/NLP/)

### Datasets

- [KAIST Corpus](https://web.archive.org/web/20230608013551/http://semanticweb.kaist.ac.kr/home/index.php/KAIST_Corpus) - corpus from the Korea Advanced Institute of Science and Technology in Korean.
- [Naver Sentiment Movie Corpus in Korean](https://github.com/e9t/nsmc/)
- [Chosun Ilbo archive](http://srchdb1.chosun.com/pdf/i_archive/) - dataset in Korean from a major South Korean newspaper.
- [Chat data](https://github.com/songys/Chatbot_data) - chatbot data in Korean.
- [Petitions](https://github.com/akngs/petitions) - expired petition data from the Blue House National Petition Site.
- [Korean Parallel corpora](https://github.com/j-min/korean-parallel-corpora) - NMT dataset for Korean to French and Korean to English.
- [KorQuAD](https://korquad.github.io/) - Korean SQuAD dataset (v1.0 and v2.1) with Wiki HTML source.

</details>

<details>
<summary>

### NLP in Persian

</summary>

[Back to Top](#contents)

### Libraries

- [Hazm](https://github.com/roshan-research/hazm) - Persian NLP toolkit.
- [Parsivar](https://github.com/ICTRC/Parsivar) - Persian language processing toolkit.
- [Perke](https://github.com/alirezatheh/perke) - Unsupervised graph-based Persian keyphrase extraction (TextRank, SingleRank, TopicRank, PositionRank, MultipartiteRank), CLI, and native Persian RTL visualizations.
- [Perstem](https://github.com/jonsafari/perstem) - Persian stemmer, morphological analyzer, and partial POS tagger.
- [ParsiAnalyzer](https://github.com/NarimanN2/ParsiAnalyzer) - Persian analyzer for Elasticsearch.

Historical tooling:

- [virastar](https://github.com/aziz/virastar) *(archived)* - Persian text cleaning and normalization.

### Models

- [ParsBERT](https://github.com/hooshvare/parsbert) - Persian BERT.
- [PersianMind](https://huggingface.co/universitytehran/PersianMind-v1.0) (2023-2024) - Persian instruction-tuned LM.
- [Dorna](https://huggingface.co/PartAI/Dorna-Llama3-8B-Instruct) (Part AI, 2024) - Llama-3-based Persian instruction model.

### Datasets

- [Bijankhan Corpus](https://dbrg.ut.ac.ir/بیژن%E2%80%8Cخان/) - tagged corpus suitable for Persian (Farsi) NLP research, ~2.6M manually tagged words across 40 POS tags.
- [Uppsala Persian Corpus (UPC)](https://sites.google.com/site/mojganserajicom/home/upc) - large freely available Persian corpus, 2.7M tokens annotated with 31 POS tags.
- [Large-Scale Colloquial Persian](https://lindat.mff.cuni.cz/repository/items/723ec0e3-db9a-4fb4-84a7-ebc739ac7294) - LSCP, a corpus of 120M sentences from 27M Persian tweets with dependency, part-of-speech, and sentiment annotations. See the [dataset paper](https://aclanthology.org/2020.lrec-1.776/).
- [ArmanPersoNERCorpus](https://github.com/HaniehP/PersianNER) - 250K tokens, 7,682 sentences with NER tags in IOB format.
- [FarsiYar PersianNER](https://github.com/Text-Mining/Persian-NER) - ~25M tokens, ~1M Persian sentences from [Persian Wikipedia Corpus](https://github.com/Text-Mining/Persian-Wikipedia-Corpus).
- [PERLEX](http://farsbase.net/PERLEX.html) - first Persian dataset for relation extraction (translated SemEval-2010 Task 8).
- [Persian Syntactic Dependency Treebank](http://dadegan.ir/catalog/perdt) - 29,982 annotated sentences covering most verbs of the Persian valency lexicon.
- [Uppsala Persian Dependency Treebank (UPDT)](http://stp.lingfil.uu.se/~mojgan/UPDT.html) - dependency-based syntactically annotated corpus.
- [Hamshahri](https://dbrg.ut.ac.ir/hamshahri/) - standard reliable Persian text collection used at CLEF 2008-2009.

</details>

<details>
<summary>

### NLP in Polish

</summary>

[Back to Top](#contents)

- [Polish-NLP](https://github.com/ksopyla/awesome-nlp-polish) - curated list of resources dedicated to Polish NLP: models, tools, and datasets.

</details>

<details>
<summary>

### NLP in Portuguese

</summary>

[Back to Top](#contents)

- [Portuguese-nlp](https://github.com/ajdavidl/Portuguese-NLP) - curated list of Portuguese NLP resources and tools.

### Models

- [BERTimbau](https://github.com/neuralmind-ai/portuguese-bert) - BERT for Brazilian Portuguese.
- [Sabiá](https://huggingface.co/maritaca-ai) (Maritaca AI, 2023-2024) - Portuguese-focused open LMs.
- [Albertina](https://huggingface.co/PORTULAN) (PORTULAN, 2023-2024) - encoder-only Portuguese LMs for both PT-PT and PT-BR.

</details>

<details>
<summary>

### NLP in Spanish

</summary>

[Back to Top](#contents)

### Libraries

- [spanlp](https://github.com/jfreddypuentes/spanlp) - Python library to detect, censor, and clean profanity, hate speech, and bullying in Spanish, with data from 21 Spanish-speaking countries.

### Data

- [Colombian Political Speeches](https://github.com/dav009/LatinamericanTextResources/tree/master/corpora) - XML corpora of speeches by Álvaro Uribe and Juan Manuel Santos.
- [Copenhagen Treebank](https://mbkromann.github.io/copenhagen-dependency-treebank/)
- [Spanish Billion Words Corpus with Word2Vec embeddings](https://github.com/crscardellino/sbwce)
- [Compilation of Spanish Unannotated Corpora](https://github.com/josecannete/spanish-unannotated-corpora)

### Models and Embeddings

- [BETO](https://github.com/dccuchile/beto) - BERT for Spanish.
- [RoBERTa-bne](https://huggingface.co/PlanTL-GOB-ES/roberta-base-bne) - Spanish RoBERTa trained on the Spanish National Library corpus.
- [Latxa](https://github.com/hitz-zentroa/latxa) (2024) - open foundation LM for Basque, also covers Spanish.
- [Salamandra](https://huggingface.co/BSC-LT/salamandra-7b) (BSC, 2024) - multilingual LM with strong Spanish coverage from the Barcelona Supercomputing Center.
- [RigoChat](https://huggingface.co/IIC/RigoChat-7b-v2) (2024) - Spanish-instruction-tuned open model.
- [Spanish Word Embeddings (multiple methods/corpora)](https://github.com/dccuchile/spanish-word-embeddings)
- [Spanish fastText Embeddings](https://github.com/BotCenter/spanishWordEmbeddings)
- [Spanish sent2vec Sentence Embeddings](https://github.com/BotCenter/spanishSent2Vec)

</details>

<details>
<summary>

### NLP in Thai

</summary>

[Back to Top](#contents)

### Libraries

- [PyThaiNLP](https://github.com/PyThaiNLP/pythainlp) - Thai NLP in Python.
- [JTCC](https://github.com/wittawatj/jtcc) - character cluster library in Java.
- [CutKum](https://github.com/pucktada/cutkum) - word segmentation with deep learning in TensorFlow.
- [Thai Language Toolkit](https://pypi.python.org/pypi/tltk/) - tokenization and POS tagging.
- [SynThai](https://github.com/KenjiroAI/SynThai) - word segmentation and POS tagging using deep learning.

### Models

- [WangchanBERTa](https://github.com/vistec-AI/thai2transformers) - pretrained Thai language model.
- [Typhoon](https://huggingface.co/scb10x) (SCB 10X, 2024) - open Thai LLM family.
- [OpenThaiGPT](https://huggingface.co/openthaigpt) (2023-2024) - open Thai instruction-tuned models.
- [Sailor](https://github.com/sail-sg/sailor-llm) - open Southeast-Asian LM family covering Thai.

### Data

- [Inter-BEST](https://www.nectec.or.th/corpus/index.php?league=pm) - text corpus with 5M words and word segmentation.
- [Prime Minister 29](https://github.com/PyThaiNLP/lexicon-thai/tree/master/thai-corpus/Prime%20Minister%2029) - dataset of speeches by the current Prime Minister of Thailand.

</details>

<details>
<summary>

### NLP in Ukrainian

</summary>

[Back to Top](#contents)

- [awesome-ukrainian-nlp](https://github.com/asivokon/awesome-ukrainian-nlp) - curated list of Ukrainian NLP datasets, models, etc.
- [UkrainianLT](https://github.com/Helsinki-NLP/UkrainianLT) - curated list focused on machine translation and speech processing.

</details>

<details>
<summary>

### NLP in Urdu

</summary>

[Back to Top](#contents)

### Libraries

- [urduhack](https://github.com/urduhack/urduhack) - NLP library for Urdu.

### Datasets

- [Collection of Urdu datasets](https://github.com/mirfan899/Urdu) - POS, NER, and other NLP tasks.

</details>

<details>
<summary>

### NLP in Uzbek

</summary>

[Back to Top](#contents)

### Datasets

- [SOAS English-Uzbek RAG Evaluation](https://github.com/rajantripathi/soas-rag-evaluation) - Bilingual retrieval-evaluation benchmark for culturally grounded RAG. 400 rows, EN+UZ, MIT/CC-BY-4.0.

</details>

<details>
<summary>

### NLP in Vietnamese

</summary>

[Back to Top](#contents)

### Libraries

- [underthesea](https://github.com/undertheseanlp/underthesea) - Vietnamese NLP toolkit.
- [vn.vitk](https://github.com/phuonglh/vn.vitk) - Vietnamese text processing toolkit.
- [VnCoreNLP](https://github.com/vncorenlp/VnCoreNLP) - Vietnamese NLP toolkit.
- [pyvi](https://github.com/trungtv/pyvi) - Python Vietnamese core NLP toolkit.
- [VieNeu-TTS](https://github.com/pnnbao97/VieNeu-TTS) - on-device Vietnamese text-to-speech with voice cloning.

### Models and Embeddings

- [PhoBERT](https://github.com/VinAIResearch/PhoBERT) - pretrained LM for Vietnamese.
- [BARTpho](https://github.com/VinAIResearch/BARTpho) - sequence-to-sequence pretrained model for Vietnamese.
- [PhoGPT](https://github.com/VinAIResearch/PhoGPT) (VinAI, 2023-2024) - open generative LM for Vietnamese.
- [Vistral](https://huggingface.co/Viet-Mistral/Vistral-7B-Chat) (2024) - Mistral-based Vietnamese chat model.
- [Sailor](https://github.com/sail-sg/sailor-llm) (2024) - open multilingual LM family covering Vietnamese, Thai, Indonesian, and other Southeast Asian languages.

### Data

- [Vietnamese Treebank](https://vlsp.hpda.vn/demo/?page=resources&lang=en) - 10K sentences for the constituency parsing task.
- [BKTreeBank](https://arxiv.org/pdf/1710.05519.pdf) - Vietnamese dependency treebank.
- [UD_Vietnamese](https://github.com/UniversalDependencies/UD_Vietnamese-VTB) - Vietnamese Universal Dependency Treebank.
- [VIVOS](https://zenodo.org/records/7068130) - free Vietnamese speech corpus, 15 hours of recorded speech (HCMUS AILab).
- [VNTQcorpus(big).txt](https://web.archive.org/web/20230605162933/http://viet.jnlp.org/download-du-lieu-tu-vung-corpus) - 1.75M news sentences.
- [ViText2SQL](https://github.com/VinAIResearch/ViText2SQL) - Vietnamese Text-to-SQL semantic parsing dataset (EMNLP-2020 Findings).
- [EVB Corpus](https://github.com/qhungngo/EVBCorpus) - 20M words across 15 bilingual books, 100 parallel English-Vietnamese texts, 250 parallel law texts, 5K news articles, and 2K film subtitles.

</details>

### Other Languages

- Russian: [pymorphy3](https://github.com/no-plagiarism/pymorphy3) - morphological analysis and inflection in Python.
- Asian Languages: Thai, Lao, Chinese, Japanese, and Korean [ICU Tokenizer](https://www.elastic.co/guide/en/elasticsearch/plugins/current/analysis-icu-tokenizer.html) implementation in ElasticSearch
- Ancient Languages: [CLTK](https://github.com/cltk/cltk): The Classical Language Toolkit is a Python library and collection of texts for doing NLP in ancient languages
- Hebrew: [NLPH_Resources](https://github.com/NLPH/NLPH_Resources) - A collection of papers, corpora and linguistic resources for NLP in Hebrew

[Back to Top](#contents)

## See Also

Adjacent curated lists for topics out of scope here:

- [awesome-llm](https://github.com/Hannibal046/Awesome-LLM) - general-purpose large language model resources.
- [awesome-generative-ai](https://github.com/steven2358/awesome-generative-ai) - generative AI across modalities.
- [awesome-rag](https://github.com/Danielskry/Awesome-RAG) - retrieval-augmented generation systems and tooling.
- [awesome-prompt-engineering](https://github.com/promptslab/Awesome-Prompt-Engineering) - prompting techniques and template libraries.
- [awesome-mlops](https://github.com/visenger/awesome-mlops) - production ML, including LLM serving.

## Citation

If you find this repository useful, please consider citing this list:

```bibtex
@misc{awesome-nlp,
  title  = {Awesome NLP},
  author = {Kim, Keon Woo},
  year   = {2018},
  url    = {https://github.com/keon/awesome-nlp},
  note   = {GitHub repository}
}
```

## License
[License](./LICENSE) - CC0
