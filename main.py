"""Given cross-modal inputs, create embedding vectors for the given data.
Then, compute component wise distances between them. Outputs matplotlib pylots.
"""
import base64
import subprocess
import requests
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

poem_input = """Nature is a temple where living pillars
Sometimes unleash a confusion of words;
Man traverse it through forests of symbols
Which observe him with knowing glances.

Like extended echoes which mingle far away
In a mysterious and profound unity,
Vast as the night and as lights,
Perfumes, colors, and sounds answer each other."""

def load_wav(music_path):
    """Utility function to have the bytes from the wav file available downstream
    """
    # needs to be mono at 16 kHz, max
    # however, there's a chance this isn't needed because gemma embedding model preprocesseses it
    return subprocess.run(
        ["ffmpeg", "-v", "error", "-i", music_path, "-t", "30", "-ac", "1", "-ar", "16000", "-f", "wav", "-"],
        capture_output=True, check=True,
    ).stdout

def create_specgram(wav_file: bytes):
    # need to specify the data type for numpy to read from buffer
    # default float 32 is incorrect
    samples = np.frombuffer(wav_file, dtype=np.int16)
    return samples

def build_corpus(wav: bytes):
    """Construct the payload for ollama gemma embedding api call
    """
    painting_path = "data/Monet_Impression_Sunrise.jpg"
    with open(painting_path, "rb") as f:
        painting_input = base64.b64encode(f.read()).decode()
    music_input = base64.b64encode(wav).decode()
    corpus = [poem_input, {"image": painting_input}, {"audio": music_input}]
    return corpus

def calculate_local_distance(vector_a, vector_b):
    # i'm considering the scale of the vectors
    # so i'm choosing not to normalize
    local_distances = []
    # we are doing a component wise calculation
    for j in range(0, 768):
        component_distance = np.abs(vector_a[j] - vector_b[j])
        local_distances.append(component_distance)
    return local_distances

def calculate_cosine_similarity(vector_a, vector_b):
    """This function is not used, but keeping it here as a valauble reference
    of the typical use of the cosine similarity technqiue.
    """
    # serves as upper bound
    normalizing_factor = np.linalg.norm(vector_a) * np.linalg.norm(vector_b)

    # this is cos(theta) where 1 is parallel, pointing in the same direction
    # -1 is also parallel, but pointing in the opposite direction
    # 0 would be completely orthogonal

    # the most "similar" vectors are colinear, but point the same direction (i.e. positive score)
    # the most "different" vectors are also colinear, but are pointing oppostite directions (i.e. negative score)

    similarity = np.dot(vector_a, vector_b) / normalizing_factor
    # interpreting the similarity score as a distance
    # 0 (colinear/same dir.), 1 (orthogonal), 2 (colinear/ opposite dirs.)
    cosine_distance = 1 - similarity
    return similarity

def run():
    # it's a simple script so printing is fine
    print("loading audio data")
    audio_data = load_wav("data/Claude_Debussy_Clair_de_Lune.wav")

    # should be noted that there was pretraining data for cross-modality representation
    # but this is in no way representative of all the data models will encounter
    # so I think it's still a worthy exercise
    print("calling gemma embedding model and creating embeddings")
    request = requests.post("http://localhost:11434/api/embed",
                    json={"model": "embeddinggemma-2:740m", "input": build_corpus(audio_data)}, )

    embeddings = request.json()["embeddings"]
    main_array = np.array(embeddings)

    # poem
    first_work = main_array[0]
    # painting
    second_work = main_array[1]
    # song
    third_work = main_array[2]

    # just showing first 5 dims
    print(f"poem embeddings: {first_work[:5]}...")
    print(f"painting embeddings: {second_work[:5]}...")
    print(f"song embeddings: {third_work[:5]}...")

    # the boat, the water, the lavender haze, the orange sky, the bright streak
    painting_color_scheme = LinearSegmentedColormap.from_list(
        "monet", [ "#0a1e3c", "#3568a5", "#8e90ac", "#e19f76", "#face95"])

    # the darker built-in colormap "bone" also looks very nice, but does not
    # have the same narrative effect of matching the painting.
    print("creating plots")

    figure, axes = plt.subplots (1, 3, figsize = (18,9), facecolor = "silver", layout="constrained")

    # compare poem and painting
    local_distances = calculate_local_distance(first_work, second_work)
    local_distances_df = pd.DataFrame(local_distances)

    panel = axes[0].imshow(np.array(local_distances).reshape(-1, 1),
                cmap=painting_color_scheme, aspect="auto", vmin=0, vmax=local_distances_df.max())
    axes[0].set_xticks([])
    axes[0].set_ylabel("Embedding dimension")
    axes[0].set_title("Baudelaire Poem vs. Monet's Impression Sunrise Painting")

    # compare poem and song
    local_distances = calculate_local_distance(first_work, third_work)
    local_distances_df = pd.DataFrame(local_distances)

    panel = axes[1].imshow(np.array(local_distances).reshape(-1, 1),
                cmap=painting_color_scheme, aspect="auto", vmin=0, vmax=local_distances_df.max())
    axes[1].set_xticks([])

    axes[1].set_title("Baudelaire Poem vs. Debussy's Clair de Lune")

    # compare painting and song
    local_distances = calculate_local_distance(second_work, third_work)
    local_distances_df = pd.DataFrame(local_distances)

    axes[2].imshow(np.array(local_distances).reshape(-1, 1),
                cmap=painting_color_scheme, aspect="auto", vmin=0, vmax=local_distances_df.max())
    axes[2].set_xticks([])
    axes[2].set_title("Monet's Impression Sunrise Painting vs. Debussy's Clair de Lune")

    figure.colorbar(panel, ax=axes, location="bottom", aspect=80, label="Distances per dimension (darker = closer)")
    plt.savefig("output/local_distances_rothko_bars.png")

    # second figure starts here
    # more representational
    figure = plt.figure(figsize=(18,12), facecolor="silver", layout="constrained")

    # poem
    axes = figure.add_subplot(2, 2, 1)
    title = '\n \n “Correspondances” in Les Fleurs du Mal (1857) by Charles Baudelaire'
    axes.text(0.5, 0.5, poem_input + title, fontsize=15, bbox={"facecolor": "none", "pad": 20}, family="monospace", ha="center", va="center")
    axes.axis("off")

    # painting
    axes = figure.add_subplot(2, 2, 2)
    axes.imshow(plt.imread("data/Monet_Impression_Sunrise.jpg"))
    axes.set_title('"Impression, Sunrise" (1873) by Claude Monet', y=-0.1)
    axes.axis("off")

    # song
    axes = figure.add_subplot(2, 2, 3)
    samples = np.frombuffer(audio_data, dtype=np.int16)
    axes.specgram(samples, NFFT=2048, Fs=16000, cmap=painting_color_scheme)
    axes.set_xlabel("Time (s)")
    axes.set_ylabel("Frequency (Hz)")
    axes.set_ylim(0, 2500)
    axes.set_title('Spectrogram of "Clair de Lune" by Claude Debussy', y=-0.15)

    # unified "polar plot" comparison, mostly for aesthetic reasons
    # i think it looks interesting instead of a typical 3d gizmo plot
    axes = figure.add_subplot(2, 2, 4, projection="polar")

    # 768 "directions" all evenly placed around the circle
    angles = np.linspace(0, 2 * np.pi, 768, endpoint=False)

    # magnitude of each of the 768 dimensions
    # elementwise abs value, not the vector norm
    # worth noting that sign is not preserved for this viz.
    poem_spikes = np.abs(first_work)
    painting_spikes = np.abs(second_work)
    song_spikes = np.abs(third_work)

    # each spike starts on its ring and points outward
    axes.vlines(angles, 0.15, 0.15 + poem_spikes, color="#f96155", linewidth=0.8, label="Poem")
    axes.vlines(angles, 0.30, 0.30 + painting_spikes, color="#e19f76", linewidth=0.8, label="Painting")
    axes.vlines(angles, 0.45, 0.45 + song_spikes, color="#3568a5", linewidth=0.8, label= "Song")

    axes.set_ylim(0, 0.8)
    axes.axis("off")
    axes.set_title("Embedding magnitudes by dimension", family="monospace", y=-0.1)

    # legend to the right of the rings
    legend = axes.legend(loc="center left", bbox_to_anchor=(1, 0.5), frameon=False,
                        prop={"family": "monospace", "size": 12})
    for handle in legend.legend_handles:
        handle.set_linewidth(4)

    plt.savefig("output/correspondences_visuals.png")
    print("plots saved in the output/ directory")

if __name__ == "__main__":
    run()
