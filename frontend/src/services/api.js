
const API_URL = import.meta.env.VITE_API_URL || "http://127.0.0.1:8000";

// Send complaint text and receive the model prediction.
export async function predictComplaint(text) {
  const response = await fetch(`${API_URL}/predict`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({ text }),
  });

  const data = await response.json();

  if (!response.ok) {
    throw new Error(data.detail || "Prediction failed.");
  }

  return data;
}

// Check whether the model is ready to make predictions.
export async function getModelReadiness() {
  const response = await fetch(`${API_URL}/ready`);

  if (!response.ok) {
    return false;
  }

  return true;
}

// Retrieve the currently loaded model information.
export async function getModelInfo() {
  const response = await fetch(`${API_URL}/model-info`);

  if (!response.ok) {
    throw new Error("Could not retrieve model information.");
  }

  return response.json();
}
