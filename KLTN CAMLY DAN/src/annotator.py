from collections import Counter
from llm_client import LLMClient
import logging

class Annotator:
    def __init__(self, model_name="gpt-4o"):
        self.llm = LLMClient(model_name=model_name)
        # Store tuples of (text, label) for Rolling Memory
        self.memory = []
        self.memory_limit = 5

    def _format_memory(self):
        if not self.memory:
            return None
        formatted = []
        for text, label in self.memory:
            label_str = "positive" if label == 1 else "negative"
            formatted.append(f"Text: '{text}' => Label: {label_str}")
        return "\n".join(formatted)

    def _update_memory(self, text, label):
        self.memory.append((text, label))
        if len(self.memory) > self.memory_limit:
            self.memory.pop(0) # Remove oldest

    def clear_memory(self):
        self.memory = []

    def annotate_base(self, text):
        """Baseline annotation (No RM, No SC)"""
        pred = self.llm.predict_sentiment(text)
        return pred, [pred]

    def annotate_rolling_memory(self, text):
        """Rolling Memory (RM) Strategy"""
        context = self._format_memory()
        pred = self.llm.predict_sentiment(text, memory_context=context)
        
        if pred != -1:
            self._update_memory(text, pred)
        return pred, [pred]

    def annotate_self_consistency(self, text, N=5):
        """Self-Consistency (SC) Strategy"""
        predictions = []
        for _ in range(N):
            pred = self.llm.predict_sentiment(text)
            if pred != -1:
                predictions.append(pred)
                
        if not predictions:
            return 0, []
            
        majority_vote = Counter(predictions).most_common(1)[0][0]
        return majority_vote, predictions

    def annotate_rm_sc(self, text, N=5):
        """Hybrid: Rolling Memory + Self-Consistency"""
        context = self._format_memory()
        
        predictions = []
        for _ in range(N):
            pred = self.llm.predict_sentiment(text, memory_context=context)
            if pred != -1:
                predictions.append(pred)
                
        if not predictions:
            return 0, []
            
        majority_vote = Counter(predictions).most_common(1)[0][0]
        self._update_memory(text, majority_vote)
        return majority_vote, predictions
