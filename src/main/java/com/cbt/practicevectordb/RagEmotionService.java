package com.cbt.practicevectordb;

import okhttp3.*;
import org.json.JSONArray;
import org.json.JSONObject;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.stereotype.Service;
import java.util.*;

@Service
public class RagEmotionService {

    @Value("${openai.api-key}")
    private String openaiKey;

    @Value("${qdrant.host}")
    private String qdrantHost;

    @Value("${qdrant.collection}")
    private String collectionName;

    private final OkHttpClient client = new OkHttpClient();

    public Map<String, Object> analyzeEmotion(String text) throws Exception {
        // 1️⃣ 텍스트 임베딩 생성
        float[] queryEmbedding = createEmbedding(text);

        // 2️⃣ Qdrant에서 유사 문맥 검색
        List<String> contexts = searchQdrant(queryEmbedding);

        // 3️⃣ 프롬프트 조합
        String prompt = buildPrompt(text, contexts);

        // 4️⃣ GPT로 감정 분석 수행
        String llmOutput = callChatGPT(prompt);

        // 5️⃣ 결과 반환
        Map<String, Object> result = new HashMap<>();
        result.put("input", text);
        result.put("contexts", contexts);
        result.put("emotion", new JSONObject(llmOutput).toMap());
        return result;
    }

    private float[] createEmbedding(String text) throws Exception {
        JSONObject body = new JSONObject();
        body.put("model", "text-embedding-3-small");
        body.put("input", text);

        Request request = new Request.Builder()
                .url("https://api.openai.com/v1/embeddings")
                .post(RequestBody.create(body.toString(), MediaType.get("application/json")))
                .addHeader("Authorization", "Bearer " + openaiKey)
                .build();

        try (Response response = client.newCall(request).execute()) {
            String respBody = response.body().string();

            if (!response.isSuccessful()) {
                throw new RuntimeException("OpenAI API error: " + respBody);
            }

            JSONObject res = new JSONObject(respBody);

            if (!res.has("data")) {
                throw new RuntimeException("OpenAI API response missing 'data': " + respBody);
            }

            JSONArray vec = res.getJSONArray("data").getJSONObject(0).getJSONArray("embedding");
            float[] embedding = new float[vec.length()];
            for (int i = 0; i < vec.length(); i++) embedding[i] = (float) vec.getDouble(i);
            return embedding;
        }
    }


    private List<String> searchQdrant(float[] embedding) throws Exception {
        JSONObject searchReq = new JSONObject();
        searchReq.put("vector", new JSONArray(embedding));
        searchReq.put("limit", 3);

        Request request = new Request.Builder()
                .url(qdrantHost + "/collections/" + collectionName + "/points/search")
                .post(RequestBody.create(searchReq.toString(), MediaType.get("application/json")))
                .build();

        Response response = client.newCall(request).execute();
        if (!response.isSuccessful()) return Collections.emptyList();

        JSONObject res = new JSONObject(response.body().string());
        List<String> contexts = new ArrayList<>();
        JSONArray result = res.optJSONArray("result");
        if (result != null) {
            for (int i = 0; i < result.length(); i++) {
                JSONObject payload = result.getJSONObject(i).optJSONObject("payload");
                if (payload != null && payload.has("text")) {
                    contexts.add(payload.getString("text"));
                }
            }
        }
        return contexts;
    }

    private String buildPrompt(String text, List<String> contexts) {
        StringBuilder sb = new StringBuilder();
        sb.append("You are an emotion classifier.\n");
        sb.append("Given the target text and supporting contexts, classify which emotions are expressed.\n");
        sb.append("Return JSON with 'emotion' and 'confidence'.\n\n");
        sb.append("Target Text:\n").append(text).append("\n\n");
        sb.append("Supporting Contexts:\n");
        for (int i = 0; i < contexts.size(); i++) {
            sb.append((i + 1) + ") " + contexts.get(i) + "\n");
        }
        return sb.toString();
    }

    private String callChatGPT(String prompt) throws Exception {
        JSONObject body = new JSONObject();
        body.put("model", "gpt-4o-mini");
        JSONArray messages = new JSONArray();
        messages.put(new JSONObject().put("role", "system").put("content", "You are a helpful emotion classifier."));
        messages.put(new JSONObject().put("role", "user").put("content", prompt));
        body.put("messages", messages);
        body.put("response_format", new JSONObject().put("type", "json_object"));

        Request request = new Request.Builder()
                .url("https://api.openai.com/v1/chat/completions")
                .post(RequestBody.create(body.toString(), MediaType.get("application/json")))
                .addHeader("Authorization", "Bearer " + openaiKey)
                .build();

        Response response = client.newCall(request).execute();
        String resp = response.body().string();
        JSONObject json = new JSONObject(resp);
        return json.getJSONArray("choices").getJSONObject(0).getJSONObject("message").getString("content");
    }
}