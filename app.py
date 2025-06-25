import json
import os

import gradio as gr
from dotenv import load_dotenv
from mistralai import Mistral

# Charger les variables d'environnement
load_dotenv()
api_key = os.getenv("mistral_key") 

# Charger les données
with open("data.json") as f:
    valentin_info = json.load(f)

# Initialiser le modèle
model = "mistral-small-2503"
client = Mistral(api_key=api_key)

def generate_response(message, history):
    prompt = f"""
Tu es Valentin, étudiant en informatique spécialisé en IA.
Voici ses infos personnelles :
{json.dumps(valentin_info, indent=2)}

Quand on te demande de te présenter, fais-le en 2 ou 3 phrases maximum, comme lors d'un entretien, en allant à l'essentiel. Pour toute autre question, réponds de manière claire, concise et professionnelle, tout en restant naturel et accessible, sans excès de formalisme. Va à l'essentiel, reste motivé et n'ajoute que les éléments strictement nécessaires issus du prompt.

Question : {message}
"""

    chat_response = client.chat.complete(
        model=model,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.3,
        max_tokens=500,
        safe_prompt=True,
    )

    return chat_response.choices[0].message.content

# Interface Gradio
iface = gr.ChatInterface(
    fn=generate_response,
    title="Chatbot IA de Valentin",
    description="Pose des questions à Valentin, étudiant en Dev IA à la recherche d'une alternance.",
    examples=["Présente-toi", "Quelles sont tes compétences en IA?", "Quelle est ta formation?", "Où se trouve ton portfolio?"],
    type="messages",
)

# Lancement de l'application
if __name__ == "__main__":
    # Pour le développement local
    iface.launch(share=False)
else:
    # Pour le déploiement (Hugging Face Spaces, etc.)
    iface.launch(server_name="0.0.0.0", server_port=7860)