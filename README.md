# Text-to-Video Retrieval - Safety auditor

Given a policy document, the system detects violations in a video surveillance footage.

This is highly applicable to smart cities and public cameras or specific factory footage or even police cameras.

Presentation: https://docs.google.com/presentation/d/1DW28UWfK28nR-G_rB0mqrZmNZY3uNZMmDJpCxxdA-fk/edit?usp=sharing

## PoC

For the PoC, the policy document can be as simple as: "people should not be wearing hats". So the model finds scenes/images in which people wear hats and flags them.

## Tech stack

- `Open-CLIP (ViT-B-32)` - Small model - https://openai.com/index/clip/
- `cv2` - Video processing
- `ChromaDB` - database for cosine similarity
- `LLM` - querying and interpretation
- `Steamlit` - web interface

We use CLIP (https://openai.com/index/clip/) for image retreival - Visual Language ALignment.

We use an LLM to create text queries for CLIP and interpret results.

```text
Rule in PDF: "Employees must utilize personal protective equipment including high-visibility apparel."

LLM output to CLIP: "Find a person not wearing a yellow safety vest."
```

## Implementation

0. Use LLM to translate policy document to CLIP (multiple) text queries.
1. Build a script which processes videos: captures 1 frame every 1-2 seconds.
2. Run policy queries against stored frames and store the results in a database.
3. Write a script which flags the timestamps in which a violation is detected (threshold).
4. Feed violation summary to an LLM
5. Create video with detected violations.

### Further enhancement

This is challenging work for those additional credits.

- Fine-tune CLIP model using CLIP-Adapter on specific scenarios: https://arxiv.org/html/2110.04544v2

## Evaluation metrics

**visual attribution**
Use Grad-CAM to generate a heatmap over the image to show the violation - high similarity score.

**textual attribution**
Show which words were the most influential for the model's retrieval.


# Plan


## 1. Ingestion module

**Goal**: Convert continuous video into a discrete set of semantic snapshots.
**Action**: Use OpenCV to sample the video. Sampling every 1–2 seconds to capture actions.
**Technical Task**: Create a loop that extracts frames, assigns each a timestamp ID, and preps them for the CLIP encoder.


## 2. Embedding & Indexing Module

**Goal**: Turn raw pixel images into embeddings.
**Action**: Pass the extracted frames through the CLIP Image Encoder.
**Storage**: Store these 512-dimension vectors in ChromaDB. Why? This allows you to perform Nearest Neighbor searches without recalculating the video every time you ask a question.


## 3. The Semantic Query Layer

**Goal**: Translate human rules into vector math.
**Action**: Implement the Policy Parsing engine: An LLM reads the safety document and generates a Negative Query (e.g., "person without a hard hat") and a "Positive Query (e.g., "person wearing a white safety helmet").
**Vector Comparison**: Use the CLIP Text Encoder to vectorize these queries.
**Similarity Scoring**: Compute the Cosine Similarity between the text vector and the frames stored in ChromaDB.


## 4. The Reasoning & UI Module

**Goal**: Present findings and explain the logic.
**Logic**: A simple threshold check (e.g., if similarity > 0.85) flags a violation.
**Reporting**: The LLM receives the flagged timestamps and writes a summary report.
**Visualization**: Streamlit serves the video and highlights the violation timestamps.
