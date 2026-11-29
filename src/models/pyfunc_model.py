"""MLflow pyfunc wrapper so the combined model can live in the model registry.

Input:  DataFrame with a column "text" (the complaint narrative).
Output: DataFrame (see ComplaintIQPredictor.predict_frame).
Load:   mlflow.pyfunc.load_model("models:/complaintiq-model@champion")
"""
import mlflow.pyfunc

from src.models.predictor import ComplaintIQPredictor, extract_texts


class ComplaintIQModel(mlflow.pyfunc.PythonModel):
    def load_context(self, context):
        self.predictor = ComplaintIQPredictor.load(context.artifacts["bundle"])

    def predict(self, context, model_input, params=None):
        return self.predictor.predict_frame(extract_texts(model_input))
