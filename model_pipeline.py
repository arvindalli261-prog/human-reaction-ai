import torch
import torch.nn as nn
from PIL import Image
import cv2
from transformers import pipeline, CLIPProcessor, CLIPModel
import random

# For MVP, we use Hugging Face pipelines for pre-trained feature extraction
# and a mock fusion layer because training a fusion model from scratch 
# requires a large multi-modal dataset.

class MultiModalFusionDummy(nn.Module):
    """
    A conceptual architecture for how the fusion works.
    In a real production environment, you would train this model on a dataset.
    """
    def __init__(self, text_dim=512, image_dim=512):
        super(MultiModalFusionDummy, self).__init__()
        self.fc1 = nn.Linear(text_dim + image_dim, 256)
        self.fc2 = nn.Linear(256, 4) # 4 outputs: Emotion(class), Engagement(reg), Virality(reg), Attention(reg)
        
    def forward(self, text_embeds, image_embeds):
        combined = torch.cat((text_embeds, image_embeds), dim=1)
        x = torch.relu(self.fc1(combined))
        return self.fc2(x)

# Load lightweight pre-trained models (will download on first run)
print("Loading NLP Model (Sentiment)...")
nlp_model = pipeline("sentiment-analysis", model="distilbert-base-uncased-finetuned-sst-2-english")

print("Loading Vision Model (CLIP for image/text alignment)...")
try:
    vision_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
    vision_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
except Exception as e:
    print(f"Failed to load CLIP: {e}. Will use fallback heuristic.")
    vision_model = None

def extract_frame_from_video(video_path):
    """Extracts the first frame from a video file."""
    cap = cv2.VideoCapture(video_path)
    success, image = cap.read()
    cap.release()
    if success:
        # Convert BGR to RGB
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        return Image.fromarray(image)
    return None

def predict_reaction(text: str = None, media_path: str = None):
    """
    Runs text and media through encoder models, fuses them, and calculates heuristic scores.
    """
    emotion = "neutral"
    engagement = 50.0
    virality = 10.0
    attention = 30.0
    
    # 1. Text Pipeline
    if text:
        nlp_result = nlp_model(text)[0]
        # label typically 'POSITIVE' or 'NEGATIVE', score 0-1
        sentiment = nlp_result['label']
        conf = nlp_result['score']
        
        if sentiment == "POSITIVE":
            emotion = "happy" if conf > 0.9 else "excited"
            engagement += 15 * conf
            virality += 20 * conf
            attention += 10 * conf
        else:
            emotion = "angry" if conf > 0.9 else "sad"
            engagement += 10 * conf
            virality += 15 * conf # negative content can go viral
            attention += 20 * conf # anger captures attention
            
    # 2. Vision Pipeline (Image or Video)
    if media_path:
        image = None
        if media_path.lower().endswith(('.mp4', '.avi', '.mov')):
            image = extract_frame_from_video(media_path)
            # Videos inherently have higher engagement and attention
            engagement += 20
            attention += 25
            virality += 15
        else:
            try:
                image = Image.open(media_path).convert("RGB")
                # Images add some engagement
                engagement += 10
                attention += 15
                virality += 5
            except Exception as e:
                print("Error opening image:", e)
                
        # Run CLIP if available to see how engaging the image is
        if image and vision_model:
            # We check if image aligns with "exciting", "boring", "beautiful"
            labels = ["exciting and engaging", "boring and dull", "beautiful and inspiring"]
            inputs = vision_processor(text=labels, images=image, return_tensors="pt", padding=True)
            outputs = vision_model(**inputs)
            logits_per_image = outputs.logits_per_image
            probs = logits_per_image.softmax(dim=1).detach().numpy()[0]
            
            # Boost scores if "exciting" has high probability
            if probs[0] > probs[1]:
                engagement += 15 * probs[0]
                virality += 20 * probs[0]
                emotion = "excited"

    # Normalize outputs to be within 0-100%
    engagement = min(max(engagement + random.uniform(-5, 5), 0), 100)
    virality = min(max(virality + random.uniform(-2, 8), 0), 100)
    attention = min(max(attention + random.uniform(-5, 5), 0), 100)

    # If no input
    if not text and not media_path:
        emotion = "neutral"
        engagement = 0
        virality = 0
        attention = 0

    return {
        "emotion": emotion.capitalize(),
        "engagement_score": round(float(engagement), 1),
        "virality_probability": round(float(virality), 1),
        "attention_score": round(float(attention), 1)
    }
