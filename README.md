# Symbol Forest: Correspondences Between Multimodal Embedding Vectors

> Nature is a temple where living pillars\
> Sometimes unleash a confusion of words;\
> Man traverses it through forests of symbols\
> Which observe him with knowing glances.

> Like extended echoes which mingle far away\
> In a mysterious and profound unity,\
> Vast as the night and as light,\
> Perfumes, colors, and sounds answer each other.
>
> — from "Correspondances" in *Les Fleurs du Mal* (1857) by Charles Baudelaire

<img width="1800" height="1200" alt="correspondences_visuals" src="https://github.com/user-attachments/assets/32106469-b94f-45ee-882c-d7aebee57706" />


## Inspiration
Upon retrospective analysis, both the symbolist movement and French impressionism have been characterized by the intermixing of genre and thus different sensations. One could even say; different modalities. Making comparisons between different artistic pracices

I've always been a bit mystified regarding how large language models work with embedding vectors for information retrieval. Specifically, I found the visual/geometric representation (or lack thereof) of them mysterious. I wonder how it's even possible to represent such ambiguous semantic information, when as humans we often struggle to define properties of associated to art?

## Background

When you upload any type of file to an AI provider, often it will undergo an embedding process. The piece of data (once tokenized) gets transformed into a "point" in 768 dimensional space. Plainly, the output is a 1 row, 768 column vector of floating point numbers.

These embeddings are usually not analyzed is isolation. They are compared to other vectors and various techniques are used to retrieve the most relevant embeddings. Often this is an optimization problem balancing "similarity" and "novelty." The most relevant vectors are returned and provided as context for the model to generate an informed response. The most common thing to see out in the wild is the use of cosine similarity. As in, you see how "parallel" the two vectors are and assign a score and rank the results. In the code, I provide some comments explaining this further.

## Description of Project 

The embeddings are computed via an Ollama local api call. I used the [EmbeddingGemma 2](https://arxiv.org/abs/2610.37364) model.

The main script uses these embeddings and first calculates a "local distance" between each pair combination. I'm most interested in the structure of the vector, so I actually want to measure the semantic distance between each dimension (usually it's a "global" cosine distance function on the sum of all the dimensions in the vector). I then use matplotlib to create an abstract plot with a color legend that corresponds to the distance between each dimension.  

For the introductory figure, I also included two other representations. There is a spectrogram of `.wav` file of Debussy's Clair de Lune; as well as a radial polar plot of all three works. The polar plot uses the absolute magnitudes of each dimension per work.

It is to be noted that retrieval augmented generation (RAG) this is just one use of vector embedidngs. Embeddings are used as part of the model training process as well. Interestingly, in representation learning, models tend to actually "diffuse' the information across the vector versus taking a typical granular approach when comparing to human knowledge creation. See this paper on [Matryoshka Representation Learning](https://arxiv.org/abs/2205.13147) for more information.

<img width="1800" height="900" alt="local_distances_rothko_bars" src="https://github.com/user-attachments/assets/50ce9d4d-70ce-4bb7-890f-b3182a227b0f" />

## Conclusion

I learned several unexpected things when doing this small project. First, the importance of normalization of your data in order to have a meaningful visual representation. Specifically, the colormap palette needed a well thought out mapping such that the output is faithful and there isn't any pseudo-interpolation. I feel like this problem consistently comes up in any sort of visual representation/interpolation of complex data. Sounds boring, but I learned way more about creating matplotlib plots quickly within my code. Most importantly though, pretty much anything can be put into a matrix if you try hard enough. :)

## How to Run
If you do not already have `uv` installed, you can install directly from astral with `curl`:
```
# Assuming macOS / Linux
curl -LsSf https://astral.sh/uv/install.sh | sh
```
Or just use `pip`
```
pip install uv
```
Then, do `uv sync` to install the needed packages.

```
uv sync
```

Make sure you have [ollama](https://docs.ollama.com/quickstart) set up and have the embedding model downloaded locally.

```
ollama pull embeddinggemma-2:740m
```

Finally, to run the program just run
```
uv run main.py
```
The output will be matplotlib pyplots into the `output` directory.

#### Future Directions
- Explore other types of distance or rephrase the problem in terms of set theory in order to the use the Jacard index or Otsuka–Ochiai coefficient.
- Do cluster analysis (want to try out t-distributed stochastic neightbor embedding)
- Try with music scores from the IMSLP (International Music Score Library) database

#### Misc.
If you notice any mistakes, feel free to contact me or make a PR. This project was just for fun, but I definitely want to avoid making any outright incorrect statements. Enjoy!

#### Sources
Cummins, L. (01 Jan. 2006). Debussy and the Fragment. Leiden, The Netherlands: Brill. https://doi.org/10.1163/9789401203340

Kusupati, A., Bhatt, G., Rege, A., Wallingford, M., Sinha, A., Ramanujan, V., Howard-Snyder, W., Chen, K., Kakade, S., Jain, P., & Farhadi, A. (2022). Matryoshka representation learning (arXiv:2205.13147). arXiv. https://doi.org/10.48550/arXiv.2205.13147

Vera, H. S., Dua, S., Andonov, J., Smoot, S., Russo, S., Llanos, I., ... & Seyedhosseini, M. (2026). EmbeddingGemma 2: Unified and efficient multimodal representations. arXiv preprint arXiv:2610.37364. https://doi.org/10.48550/arXiv.2610.37364
