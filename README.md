# model-study
```
candle 可以部署uer/roberta-base-finetuned-dianping-chinese模型，并使用wordpiece/bpe分词器么？

是的，完全可以。事实上，使用 Candle 部署通常比 rust-bert 更适合生产环境，因为：

无 LibTorch 依赖：编译出的二进制文件非常小（几十 MB vs 几百 MB），且不需要安装复杂的 C++ 库。

部署轻量：非常适合容器化（Docker）和 Serverless 环境。

完全掌控：你可以更精细地控制内存和线程。

针对 uer/roberta-base-finetuned-dianping-chinese 这个模型，虽然名字带 RoBERTa，但 UER 的中文模型通常在架构配置上兼容 BERT，并且使用 WordPiece 分词。

以下是使用 Candle + Actix-web + Tokenizers 的完整实现方案。

1. 项目配置 (Cargo.toml)
你需要引入 candle 相关库以及 tokenizers。

Ini, TOML
[package]
name = "candle_sentiment_service"
version = "0.1.0"
edition = "2021"

[dependencies]
# Web 框架
actix-web = "4"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"

# Candle 核心与模型
candle-core = "0.8"
candle-nn = "0.8"
candle-transformers = "0.8"

# 分词器 (Hugging Face 官方 Rust 实现)
tokenizers = { version = "0.19", default-features = false, features = ["onig"] }

# Hugging Face Hub (用于下载模型)
hf-hub = "0.3"

# 错误处理与异步
anyhow = "1.0"
tokio = { version = "1", features = ["full", "macros"] }
2. 核心代码 (src/main.rs)
这个实现处理了两个关键点：

加载 PyTorch 权重：因为该模型在 HF 上默认只有 pytorch_model.bin，我们需要用 Candle 的 from_pth 来读取它（无需安装 PyTorch）。

BERT 架构兼容：使用 BertForSequenceClassification。

Rust
use actix_web::{post, web, App, HttpResponse, HttpServer, Responder};
use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertConfig, BertForSequenceClassification, Config};
use hf_hub::{api::sync::Api, Repo, RepoType};
use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use tokenizers::Tokenizer;

// --- 数据结构 ---

#[derive(Deserialize)]
struct SentimentRequest {
    text: String,
}

#[derive(Serialize)]
struct SentimentResponse {
    sentiment: String,
    score: f64,
}

struct AppState {
    model: Mutex<BertForSequenceClassification>,
    tokenizer: Tokenizer,
    device: Device,
}

// --- 模型加载逻辑 ---

fn load_model_and_tokenizer() -> Result<(BertForSequenceClassification, Tokenizer, Device)> {
    // 1. 选择设备 (优先使用 GPU/Metal，否则 CPU)
    let device = Device::cuda_if_available(0)
        .or_else(|_| Device::new_metal(0))
        .unwrap_or(Device::Cpu);
    
    println!("正在使用设备: {:?}", device);

    // 2. 连接 Hugging Face Hub
    let api = Api::new()?;
    let repo = api.repo(Repo::new(
        "uer/roberta-base-finetuned-dianping-chinese".to_string(),
        RepoType::Model,
    ));

    // 3. 下载必要文件
    println!("正在下载/加载模型文件...");
    let config_filename = repo.get("config.json")?;
    let vocab_filename = repo.get("vocab.txt")?;
    let weights_filename = repo.get("pytorch_model.bin")?;

    // 4. 加载配置
    let config_content = std::fs::read_to_string(config_filename)?;
    let mut config: BertConfig = serde_json::from_str(&config_content)?;
    
    // UER 模型的一个特殊修正：确保它知道这是一个分类任务
    // 原始 config 可能没有 id2label，这里手动做一个简单的映射（假设 0: negative, 1: positive）
    if config.id2label.is_none() {
        let mut id2label = std::collections::HashMap::new();
        id2label.insert(0, "negative".to_string());
        id2label.insert(1, "positive".to_string());
        config.id2label = Some(id2label);
    }

    // 5. 加载分词器 (BERT WordPiece)
    // tokenizers 库可以直接解析 vocab.txt 创建 BERT 分词器
    let tokenizer = Tokenizer::from_pretrained("uer/roberta-base-finetuned-dianping-chinese", None)?;

    // 6. 加载权重并构建模型
    // 注意：这里使用 from_pth 直接读取 PyTorch 的二进制文件
    let vb = VarBuilder::from_pth(&weights_filename, DType::F32, &device)?;
    let model = BertForSequenceClassification::load(vb, &config)?;

    println!("模型加载完成！");
    Ok((model, tokenizer, device))
}

// --- HTTP Handler ---

#[post("/predict")]
async fn predict(data: web::Data<AppState>, req: web::Json<SentimentRequest>) -> impl Responder {
    let model_process = || -> Result<SentimentResponse> {
        let model = data.model.lock().unwrap();
        let tokenizer = &data.tokenizer;
        let device = &data.device;

        // 1. 分词
        // encode 会自动处理 [CLS], [SEP] 和 padding
        let encoding = tokenizer.encode(req.text.clone(), true)
            .map_err(|e| anyhow::anyhow!(e))?;
            
        let input_ids = Tensor::new(encoding.get_ids(), device)?.unsqueeze(0)?;
        let token_type_ids = Tensor::new(encoding.get_type_ids(), device)?.unsqueeze(0)?;
        
        // 2. 推理 (Forward Pass)
        let output = model.forward(&input_ids, &token_type_ids, None)?;
        
        // 3. 后处理 (Softmax)
        let scores = candle_nn::ops::softmax(&output, 1)?;
        let scores_vec: Vec<f32> = scores.to_vec1()?; // 获取概率分布
        
        // 简单的 argmax 获取最大概率的标签
        let (label_idx, max_score) = scores_vec.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();

        let label = match label_idx {
            0 => "negative",
            1 => "positive",
            _ => "unknown",
        };

        Ok(SentimentResponse {
            sentiment: label.to_string(),
            score: *max_score as f64,
        })
    };

    match model_process() {
        Ok(resp) => HttpResponse::Ok().json(resp),
        Err(e) => {
            eprintln!("推理错误: {:?}", e);
            HttpResponse::InternalServerError().body("Inference Failed")
        }
    }
}

#[actix_web::main]
async fn main() -> std::io::Result<()> {
    // 初始化模型
    let (model, tokenizer, device) = load_model_and_tokenizer()
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;

    let app_state = web::Data::new(AppState {
        model: Mutex::new(model),
        tokenizer,
        device,
    });

    println!("服务启动于: http://127.0.0.1:8080");

    HttpServer::new(move || {
        App::new()
            .app_data(app_state.clone())
            .service(predict)
    })
    .bind(("127.0.0.1", 8080))?
    .run()
    .await
}
3. 重点解析：分词与模型架构
分词器 (Tokenizer)
虽然你问到了 WordPiece/BPE，但实际上 tokenizers crate 的 Tokenizer::from_pretrained 非常智能。

当你传入 uer/roberta-base-finetuned-dianping-chinese 时，它会发现该仓库里有一个 tokenizer_config.json 或 vocab.txt。

对于这个特定的 UER 模型，它会自动构建一个 BertWordPieceTokenizer。

你不需要手动编写 BPE 逻辑，crate 会自动处理中文分词、Mapping 到 ID、添加 [CLS] [SEP] 等特殊 Token。

为什么用 BertForSequenceClassification？
虽然模型名叫 "RoBERTa"，但 UER (Universal Encoder Representations) 团队发布的大多数早期中文预训练模型，其 config.json 中的 model_type 往往是 bert，且没有 RoBERTa 特有的 input embedding 偏移。 在 Candle 中，直接使用 BertForSequenceClassification 配合 UER 的权重文件是最稳妥的。

权重加载 (VarBuilder)
Rust-bert 使用 LibTorch 加载 pytorch_model.bin。

Candle 纯 Rust，但它通过 VarBuilder::from_pth 实现了读取 PyTorch 格式文件的能力（需要 candle-core 支持）。

优化建议： 如果你追求极致启动速度，可以先用 Python 脚本将模型转换为 .safetensors 格式，然后用 VarBuilder::from_safetensors 加载，速度会快非常多且内存占用更低。

4. 运行测试
Bash
# 运行服务 (必须加 release，否则推理极慢)
cargo run --release
测试命令：

Bash
curl -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "酒店环境非常差，隔音效果不好，完全睡不着。"}'
输出示例：

JSON
{
  "sentiment": "negative",
  "score": 0.9876
}
总结
使用 Candle 部署该模型是 可行且推荐 的。相比 rust-bert，你少了一个巨大的 LibTorch 动态库依赖，Docker 镜像大小可能从 2GB+ 降至 100MB 左右（取决于是否包含 CUDA 库），非常适合现代云原生部署。

把前面生成的代码，从actix-web 切换为axum

没问题，这是将前面的 Candle 推理代码从 Actix-web 迁移到 Axum (v0.7) 的版本。

Axum 是目前 Rust 生态中最流行的 Web 框架之一，它的特点是更符合 Rust 的原生异步模型（基于 Tokio 和 Tower），并且状态管理（State Management）更加类型安全。

1. 修改依赖 (Cargo.toml)
我们需要移除 actix-web，添加 axum 和 tokio。

Ini, TOML
[package]
name = "candle_axum_sentiment"
version = "0.1.0"
edition = "2021"

[dependencies]
# Web 框架
axum = "0.7"
serde = { version = "1.0", features = ["derive"] }
serde_json = "1.0"

# Candle 核心与模型 (保持不变)
candle-core = "0.8"
candle-nn = "0.8"
candle-transformers = "0.8"

# 分词器 (保持不变)
tokenizers = { version = "0.19", default-features = false, features = ["onig"] }

# Hugging Face Hub (保持不变)
hf-hub = "0.3"

# 工具
anyhow = "1.0"
tokio = { version = "1", features = ["full", "macros"] }
tracing = "0.1"
tracing-subscriber = "0.3"
2. 核心代码 (src/main.rs)
主要变化点：

State 管理：Actix 使用 web::Data，Axum 使用 Arc<AppState> 并通过 State 提取器注入。

路由定义：使用 Router::new() 和 .route()。

Handler 签名：参数改为 State<Arc<AppState>> 和 Json<Request>。

服务器启动：Axum 0.7 使用 axum::serve 配合 tokio::net::TcpListener。

Rust
use axum::{
    extract::State,
    http::StatusCode,
    routing::post,
    Json, Router, response::IntoResponse,
};
use anyhow::Result;
use candle_core::{Device, Tensor, DType};
use candle_nn::VarBuilder;
use candle_transformers::models::bert::{BertConfig, BertForSequenceClassification, Config};
use hf_hub::{api::sync::Api, Repo, RepoType};
use serde::{Deserialize, Serialize};
use std::sync::{Arc, Mutex};
use tokenizers::Tokenizer;

// --- 数据结构 ---

#[derive(Deserialize)]
struct SentimentRequest {
    text: String,
}

#[derive(Serialize)]
struct SentimentResponse {
    sentiment: String,
    score: f64,
}

// Axum 的 State 通常需要被 Arc 包裹以便在线程间共享
// 这里我们在 AppState 内部使用 Mutex 来保护模型，因为 Candle 的模型不是线程安全的（内部有 RefCell）
struct AppState {
    model: Mutex<BertForSequenceClassification>,
    tokenizer: Tokenizer,
    device: Device,
}

// --- 模型加载逻辑 (与之前完全相同) ---

fn load_model_and_tokenizer() -> Result<(BertForSequenceClassification, Tokenizer, Device)> {
    let device = Device::cuda_if_available(0)
        .or_else(|_| Device::new_metal(0))
        .unwrap_or(Device::Cpu);
    
    println!("正在使用设备: {:?}", device);

    let api = Api::new()?;
    let repo = api.repo(Repo::new(
        "uer/roberta-base-finetuned-dianping-chinese".to_string(),
        RepoType::Model,
    ));

    println!("正在加载模型文件...");
    let config_filename = repo.get("config.json")?;
    let weights_filename = repo.get("pytorch_model.bin")?;

    let config_content = std::fs::read_to_string(config_filename)?;
    let mut config: BertConfig = serde_json::from_str(&config_content)?;
    
    if config.id2label.is_none() {
        let mut id2label = std::collections::HashMap::new();
        id2label.insert(0, "negative".to_string());
        id2label.insert(1, "positive".to_string());
        config.id2label = Some(id2label);
    }

    let tokenizer = Tokenizer::from_pretrained("uer/roberta-base-finetuned-dianping-chinese", None)?;
    
    let vb = VarBuilder::from_pth(&weights_filename, DType::F32, &device)?;
    let model = BertForSequenceClassification::load(vb, &config)?;

    println!("模型加载完成！");
    Ok((model, tokenizer, device))
}

// --- Axum Handler ---

async fn predict(
    // 使用 State 提取器获取共享状态
    State(state): State<Arc<AppState>>,
    // 使用 Json 提取器解析请求体
    Json(req): Json<SentimentRequest>,
) -> impl IntoResponse {
    
    // 为了不阻塞 Tokio 的异步运行时，CPU 密集型任务最好放入 spawn_blocking
    // 但为了代码简洁，这里演示直接调用。
    // 如果是高并发生产环境，请务必使用 tokio::task::spawn_blocking
    
    let result = (|| -> Result<SentimentResponse> {
        let model = state.model.lock().unwrap(); // 获取锁
        let tokenizer = &state.tokenizer;
        let device = &state.device;

        // 1. 分词
        let encoding = tokenizer.encode(req.text.clone(), true)
            .map_err(|e| anyhow::anyhow!(e))?;
            
        let input_ids = Tensor::new(encoding.get_ids(), device)?.unsqueeze(0)?;
        let token_type_ids = Tensor::new(encoding.get_type_ids(), device)?.unsqueeze(0)?;
        
        // 2. 推理
        let output = model.forward(&input_ids, &token_type_ids, None)?;
        
        // 3. 后处理
        let scores = candle_nn::ops::softmax(&output, 1)?;
        let scores_vec: Vec<f32> = scores.to_vec1()?;
        
        let (label_idx, max_score) = scores_vec.iter().enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .unwrap();

        let label = match label_idx {
            0 => "negative",
            1 => "positive",
            _ => "unknown",
        };

        Ok(SentimentResponse {
            sentiment: label.to_string(),
            score: *max_score as f64,
        })
    })();

    match result {
        Ok(resp) => (StatusCode::OK, Json(resp)).into_response(),
        Err(e) => {
            eprintln!("推理错误: {:?}", e);
            (StatusCode::INTERNAL_SERVER_ERROR, "Inference Failed").into_response()
        }
    }
}

// --- Main ---

#[tokio::main]
async fn main() -> Result<()> {
    // 初始化日志
    tracing_subscriber::fmt::init();

    // 1. 加载模型
    let (model, tokenizer, device) = load_model_and_tokenizer()?;

    // 2. 构建共享状态 (Axum 要求状态必须是 Send + Sync，通常用 Arc 包裹)
    let shared_state = Arc::new(AppState {
        model: Mutex::new(model),
        tokenizer,
        device,
    });

    // 3. 构建路由
    let app = Router::new()
        .route("/predict", post(predict))
        .with_state(shared_state);

    // 4. 绑定端口并启动
    let listener = tokio::net::TcpListener::bind("0.0.0.0:8080").await?;
    println!("Axum 服务启动于: http://0.0.0.0:8080");
    
    axum::serve(listener, app).await?;
    
    Ok(())
}
3. 如何运行
和之前一样，因为推理是计算密集型的，请务必使用 release 模式：

Bash
cargo run --release
测试命令：

Bash
curl -X POST http://127.0.0.1:8080/predict \
  -H "Content-Type: application/json" \
  -d '{"text": "虽然价格有点贵，但是服务和环境绝对值回票价。"}'
4. 代码关键点解析 (Axum vs Actix)
功能	Actix-web 实现	Axum 实现
应用构建	App::new().service(...)	Router::new().route(...)
状态共享	web::Data<AppState>	State<Arc<AppState>>
状态注入	.app_data(data)	.with_state(shared_state)
JSON处理	web::Json<T>	Json<T>
返回值	HttpResponse	impl IntoResponse (元组或Json)
监听器	内置 HTTP Server	tokio::net::TcpListener + axum::serve
5. 生产环境优化建议 (Spawn Blocking)
上面的代码虽然能跑，但有一个潜在问题：推理计算会占用 Tokio 的工作线程。在极高并发下，这会阻塞其他请求的处理。

在 Axum 中，最佳实践是将计算密集型任务扔到 tokio::task::spawn_blocking 中。以下是优化后的 predict 函数片段：

Rust
async fn predict(
    State(state): State<Arc<AppState>>, // 注意这里克隆的是 Arc，成本很低
    Json(req): Json<SentimentRequest>,
) -> impl IntoResponse {
    
    // 将整个推理过程放入阻塞线程池
    let result = tokio::task::spawn_blocking(move || {
        // 在这里获取锁，进行计算
        let model = state.model.lock().unwrap();
        // ... 原本的推理代码 ...
        // 注意：Move 闭包会将 state (Arc) 移动进来
        // 返回 Result<SentimentResponse>
    }).await; // await 等待阻塞线程完成

    // 处理 join error 和推理 error
    match result {
        Ok(Ok(resp)) => (StatusCode::OK, Json(resp)).into_response(),
        _ => (StatusCode::INTERNAL_SERVER_ERROR, "Error").into_response(),
    }
}
对于简单的演示或低并发内部服务，第一版代码已经足够使用了。
```

```
给一个ORT (ONNX Runtime) 部署uer/roberta-base-finetuned-dianping-chinese模型，使用wordpiece/bpe分词器，并通过axum提供http服务的例子

这是一个复杂的工程部署任务，涉及到 ONNX 模型准备、Rust 分词器、ONNX Runtime Rust 绑定以及 Axum Web 服务。

由于我无法为您准备特定模型的 ONNX 文件和分词器配置文件，我将提供一个概念清晰、结构完整且使用正确 Rust 库的示例代码框架。您需要确保将模型和分词器文件放在正确的路径下。

我们主要使用的 Rust 库包括：

axum: HTTP Web 框架。

tokio: 异步运行时。

ort: ONNX Runtime 的 Rust 绑定。

tokenizers: Hugging Face 官方的快速分词器实现。

ndarray: 用于处理张量数据。

serde/serde_json: 用于 HTTP 请求和响应的 JSON 序列化。

1. 准备工作：文件结构与依赖
首先，创建项目并添加依赖。

Cargo.toml

Ini, TOML
[package]
name = "ort_axum_server"
version = "0.1.0"
edition = "2021"

[dependencies]
# Web Server
axum = "0.7"
tokio = { version = "1", features = ["full"] }

# ONNX Runtime
ort = { version = "2.0.0", features = ["full"] } # 或者使用 onnxruntime 库

# Tokenizer
tokenizers = "0.19"

# Data Manipulation
ndarray = "0.15"

# Serialization
serde = { version = "1", features = ["derive"] }
serde_json = "1"

# Logging/Error Handling
tracing = "0.1"
tracing-subscriber = "0.3"
anyhow = "1"
文件结构（假设）：

/ort_axum_server
├── Cargo.toml
├── src
│   └── main.rs
└── assets
    ├── model.onnx  <-- 您导出的 ONNX 模型文件
    └── tokenizer.json <-- 您的 WordPiece/BPE 分词器配置文件
2. Rust 代码 (src/main.rs)
以下代码实现了加载模型、加载分词器，以及通过 Axum 提供的预测服务。

Rust
use axum::{
    extract::State,
    http::StatusCode,
    response::IntoResponse,
    routing::post,
    Json, Router,
};
use ort::{
    Environment, GraphOptimizationLevel, Session, SessionBuilder, Value,
};
use tokenizers::{
    tokenizer::{
        EncodeInput,
        Tokenizer,
    },
    PaddingParams,
    TruncationParams,
};
use ndarray::Array;
use serde::{Deserialize, Serialize};
use std::{path::Path, sync::Arc};
use anyhow::Result;

// --- 状态管理结构体 ---

// 存放应用全局状态，包括 ORT Session 和 Tokenizer
struct AppState {
    session: Session,
    tokenizer: Tokenizer,
    labels: Vec<&'static str>, // 假设是二分类：负面, 正面
}

// 使用 Arc 来安全地在多线程间共享状态
type SharedState = Arc<AppState>;

// --- API 数据结构 ---

#[derive(Deserialize)]
struct PredictRequest {
    text: String,
}

#[derive(Serialize)]
struct PredictResponse {
    prediction: String,
    confidence: f32,
}

// --- 主要逻辑函数 ---

// 1. 初始化 ORT Session 和 Tokenizer
fn initialize_model(model_path: &Path, tokenizer_path: &Path) -> Result<AppState> {
    tracing::info!("Initializing ONNX Runtime environment...");

    // 1.1 初始化 ORT Environment
    let environment = Environment::builder()
        .with_name("sentiment_analysis")
        .build()?;

    // 1.2 构建 ORT Session
    let session = SessionBuilder::new(&environment)?
        .with_optimization_level(GraphOptimizationLevel::Basic)?
        .with_model_from_file(model_path)?;

    tracing::info!("ONNX Model loaded successfully.");

    // 1.3 加载 Tokenizer
    let mut tokenizer = Tokenizer::from_file(tokenizer_path).map_err(anyhow::Error::msg)?;

    // 设置分词器的 padding 和 truncation 策略
    tokenizer.with_padding(Some(PaddingParams::default()));
    tokenizer.with_truncation(Some(TruncationParams::default()));

    tracing::info!("Tokenizer loaded successfully.");

    Ok(AppState {
        session,
        tokenizer,
        labels: vec!["负面", "正面"],
    })
}

// 2. HTTP 请求处理函数
async fn predict_handler(
    State(state): State<SharedState>,
    Json(payload): Json<PredictRequest>,
) -> Result<Json<PredictResponse>, AppError> {
    let input_text = payload.text;

    // --- 2.1 分词与预处理 ---
    let encoding = state.tokenizer
        .encode(
            EncodeInput::Single(input_text.clone().into()),
            true // 添加特殊 token (CLS/SEP)
        )
        .map_err(|e| {
            tracing::error!("Tokenization error: {:?}", e);
            AppError(StatusCode::INTERNAL_SERVER_ERROR)
        })?;

    // 模型通常需要三个输入：input_ids, attention_mask, token_type_ids
    let input_ids: Vec<i64> = encoding.get_ids().iter().map(|&id| id as i64).collect();
    let attention_mask: Vec<i64> = encoding.get_attention_mask().iter().map(|&id| id as i64).collect();
    let token_type_ids: Vec<i64> = encoding.get_type_ids().iter().map(|&id| id as i64).collect();

    let seq_len = input_ids.len();

    // 检查模型输入名称 (通常是 "input_ids", "attention_mask", "token_type_ids")
    // 请根据您的 ONNX 模型实际的输入名称进行调整
    let input_names = state.session.inputs.iter().map(|input| input.name.clone()).collect::<Vec<_>>();
    tracing::debug!("Model input names: {:?}", input_names);

    // --- 2.2 创建 ONNX Runtime 张量 ---
    let input_ids_tensor = Array::from_shape_vec((1, seq_len), input_ids).unwrap();
    let attention_mask_tensor = Array::from_shape_vec((1, seq_len), attention_mask).unwrap();
    let token_type_ids_tensor = Array::from_shape_vec((1, seq_len), token_type_ids).unwrap();

    let input_ids_ort = Value::from_array(&state.session.allocator, &input_ids_tensor)?;
    let attention_mask_ort = Value::from_array(&state.session.allocator, &attention_mask_tensor)?;
    let token_type_ids_ort = Value::from_array(&state.session.allocator, &token_type_ids_tensor)?;


    // 将输入张量放入 Map
    let inputs = vec![
        ("input_ids".to_string(), input_ids_ort),
        ("attention_mask".to_string(), attention_mask_ort),
        ("token_type_ids".to_string(), token_type_ids_ort),
    ];
    
    // --- 2.3 执行推理 ---
    let outputs = state.session.run(inputs)?;

    // --- 2.4 处理输出 logits ---
    // 假设输出是一个包含 logits 的张量 (1, Num_Classes)
    let logits_ort = &outputs[0];
    let logits_array = logits_ort.try_extract::<f32>()?.view().to_owned();

    // 假设是 (1, 2) 形状，提取并展平
    let logits = logits_array.into_raw_vec();

    // Softmax 归一化，获取概率
    let (max_logit, max_index) = logits.iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .unwrap();

    // 简单的 Softmax (这里仅用 max_index 预测即可，精确概率需要完整的 Softmax)
    let predicted_label = state.labels[max_index].to_string();
    // 简化：直接使用 Softmax(max_logit) / sum(exp(all_logits))
    let exp_sum: f32 = logits.iter().map(|&l| l.exp()).sum();
    let confidence = max_logit.exp() / exp_sum;


    tracing::info!("Input: '{}' -> Prediction: {} ({:.2}%)", input_text, predicted_label, confidence * 100.0);

    Ok(Json(PredictResponse {
        prediction: predicted_label,
        confidence,
    }))
}

// 3. 错误处理
struct AppError(StatusCode);

impl IntoResponse for AppError {
    fn into_response(self) -> axum::response::Response {
        (self.0, "Internal Server Error").into_response()
    }
}

// 将 ORT 错误转换为自定义 AppError
impl From<ort::Error> for AppError {
    fn from(err: ort::Error) -> Self {
        tracing::error!("ORT Error: {:?}", err);
        AppError(StatusCode::INTERNAL_SERVER_ERROR)
    }
}

// 4. 主函数
#[tokio::main]
async fn main() -> Result<()> {
    // 设置日志
    tracing_subscriber::fmt::init();
    
    let model_path = Path::new("./assets/model.onnx");
    let tokenizer_path = Path::new("./assets/tokenizer.json");

    // 1. 初始化模型和分词器
    let app_state = initialize_model(model_path, tokenizer_path)
        .expect("Failed to initialize model and tokenizer. Check files in ./assets");

    let shared_state = Arc::new(app_state);

    // 2. 配置 Axum 路由
    let app = Router::new()
        // POST /predict 路由，使用 predict_handler
        .route("/predict", post(predict_handler))
        .with_state(shared_state);

    // 3. 启动服务器
    let addr = "0.0.0.0:3000".parse()?;
    tracing::info!("Server listening on http://{}", addr);

    axum::Server::bind(&addr)
        .serve(app.into_make_service())
        .await?;

    Ok(())
}
3. 如何使用
模型导出： 使用 Python 和 Hugging Face 库，将 uer/roberta-base-finetuned-dianping-chinese 模型导出为 ONNX 格式。同时，获取它的 tokenizer.json 配置文件。

文件放置： 将导出的 model.onnx 和 tokenizer.json 放在项目根目录下的 assets/ 文件夹内。

运行项目：

Bash
cargo run
测试 API： 使用 curl 或任何 API 测试工具向服务发送 POST 请求：

Bash
curl -X POST http://127.0.0.1:3000/predict \
-H "Content-Type: application/json" \
-d '{"text": "这家店的味道简直太棒了，服务也很热情，五星好评！"}'
期望响应：

JSON
{
  "prediction": "正面",
  "confidence": 0.99
}
重要注意事项：

ONNX 输入名称： 您的 ONNX 模型可能没有使用标准的 input_ids, attention_mask, token_type_ids 作为输入名称。您需要查看 ONNX 模型图，并在 predict_handler 函数中进行相应的调整。

类别数量： 上述代码假设是二分类（负面/正面）。如果您的模型是多分类，请调整 AppState 中的 labels 列表。

ORT 版本： ort crate 的 API 可能会随着版本更新而有微小变化，请查阅您所用版本的官方文档。
```
