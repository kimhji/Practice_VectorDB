package com.cbt.practicevectordb;

import com.cbt.practicevectordb.RagEmotionService;
import org.springframework.web.bind.annotation.*;
import java.util.Map;

@RestController
@RequestMapping("/api")
public class EmotionController {

    private final RagEmotionService ragService;

    public EmotionController(RagEmotionService ragService) {
        this.ragService = ragService;
    }

    @PostMapping("/analyze")
    public Map<String, Object> analyze(@RequestBody Map<String, String> body) throws Exception {
        String text = body.get("text");
        return ragService.analyzeEmotion(text);
    }
}
