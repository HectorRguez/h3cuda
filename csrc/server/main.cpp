#include "core/baker.h"
#include "server/http_server.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void print_usage() {
  std::cerr << "h3cuda - Standalone MiniMax-H3 Blackwell (sm_120a) CUDA Inference Engine\n\n"
            << "Usage:\n"
            << "  h3cuda bake   --hf-dir <dir> --out-dir <dir> [--fl2va-lora <p>] [--ref2va-lora <p>]\n"
            << "  h3cuda serve  --models <dir> [--partition <fl2va|ref2va>] [--listen <host:port>]\n"
            << "              [--attention <spark|dense>] [--step-skips <0..3>] [--spark-topk <f>]\n"
            << "              [--spark-warmup <f>] [--skip-softmax <tau>] [--attn-cache-skips <0..2>]\n"
            << "              [--cuda-graph <on|off>]\n"
            << "  h3cuda render --models <dir> --prompt <text> --out <mp4> [options...]\n";
}

int frames_from_seconds(double seconds, int fps = 24) {
  if (seconds <= 0.0) throw std::runtime_error("--seconds must be positive");
  int k = std::max(0, static_cast<int>(std::ceil((seconds * fps - 5.0) / 17.0)));
  return 17 * k + 5;
}

std::string require_val(int& i, int argc, char** argv, const std::string& flag) {
  if (i + 1 >= argc) {
    throw std::runtime_error("Missing value for argument: " + flag);
  }
  return argv[++i];
}

int cmd_bake(int argc, char** argv) {
  h3cuda::BakeConfig cfg;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "--hf-dir") {
      cfg.hf_snapshot_dir = require_val(i, argc, argv, a);
    } else if (a == "--out-dir") {
      cfg.out_models_dir = require_val(i, argc, argv, a);
    } else if (a == "--fl2va-lora") {
      cfg.fl2va_lora_path = require_val(i, argc, argv, a);
    } else if (a == "--ref2va-lora") {
      cfg.ref2va_lora_path = require_val(i, argc, argv, a);
    } else if (a == "--no-fl2va") {
      cfg.bake_fl2va = false;
    } else if (a == "--no-ref2va") {
      cfg.bake_ref2va = false;
    } else if (a == "--no-text") {
      cfg.bake_text_encoder = false;
    } else if (a == "--no-video-vae") {
      cfg.bake_video_vae = false;
    } else if (a == "--no-audio-vae") {
      cfg.copy_audio_vae = false;
    } else if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    } else {
      throw std::runtime_error("Unknown bake argument: " + a);
    }
  }
  if (cfg.hf_snapshot_dir.empty() || cfg.out_models_dir.empty()) {
    throw std::runtime_error("h3cuda bake requires --hf-dir and --out-dir");
  }
  h3cuda::bake_official_weights(cfg);
  return 0;
}

bool parse_common_engine_arg(int& i, int argc, char** argv, h3cuda::ServerOptions& opts) {
  std::string a = argv[i];
  if (a == "--models" || a == "--models-dir") {
    opts.models_dir = require_val(i, argc, argv, a);
  } else if (a == "--partition") {
    opts.partition = require_val(i, argc, argv, a);
    if (opts.partition != "fl2va" && opts.partition != "ref2va") {
      throw std::runtime_error("--partition must be 'fl2va' or 'ref2va'");
    }
  } else if (a == "--checkpoint") {
    opts.checkpoint_override = require_val(i, argc, argv, a);
    if (opts.checkpoint_override.find("ref2va") != std::string::npos) {
      opts.partition = "ref2va";
    } else if (opts.checkpoint_override.find("fl2va") != std::string::npos) {
      opts.partition = "fl2va";
    }
  } else if (a == "--listen") {
    opts.listen = require_val(i, argc, argv, a);
  } else if (a == "--attention") {
    std::string v = require_val(i, argc, argv, a);
    if (v == "dense") opts.attn_mode = h3cuda::AttnMode::Dense;
    else if (v == "spark") opts.attn_mode = h3cuda::AttnMode::Spark;
    else throw std::runtime_error("--attention must be 'spark' or 'dense'");
  } else if (a == "--spark") {
    std::string v = require_val(i, argc, argv, a);
    opts.attn_mode = (v == "off" || v == "false" || v == "0") ? h3cuda::AttnMode::Dense : h3cuda::AttnMode::Spark;
  } else if (a == "--step-skips" || a == "--taylor-skips") {
    opts.step_skips = std::clamp(std::stoi(require_val(i, argc, argv, a)), 0, 3);
  } else if (a == "--step-cache") {
    std::string v = require_val(i, argc, argv, a);
    if (v == "off" || v == "none") opts.step_skips = 0;
  } else if (a == "--spark-topk") {
    opts.spark_topk = std::stof(require_val(i, argc, argv, a));
  } else if (a == "--spark-warmup") {
    opts.spark_warmup = std::stof(require_val(i, argc, argv, a));
  } else if (a == "--reblock-reuse-all" || a == "--spark-reuse-mask") {
    std::string v = require_val(i, argc, argv, a);
    opts.spark_reuse_mask = (v == "on" || v == "true" || v == "1");
  } else if (a == "--skip-softmax") {
    opts.skip_softmax_tau = std::max(0.0f, std::stof(require_val(i, argc, argv, a)));
  } else if (a == "--attn-cache-skips") {
    opts.attn_cache_skips = std::clamp(std::stoi(require_val(i, argc, argv, a)), 0, 2);
  } else if (a == "--cuda-graph") {
    std::string v = require_val(i, argc, argv, a);
    opts.use_cuda_graph = !(v == "off" || v == "false" || v == "0");
  } else if (a == "--knots") {
    opts.custom_knots = h3cuda::parse_csv_floats(require_val(i, argc, argv, a));
  } else if (a == "--shift") {
    std::string v = require_val(i, argc, argv, a);
    auto slash = v.find('/');
    if (slash != std::string::npos) {
      opts.video_shift = std::stof(v.substr(0, slash));
      opts.audio_shift = std::stof(v.substr(slash + 1));
    } else {
      opts.video_shift = std::stof(v);
    }
  } else if (a == "--quant" || a == "--sampler" || a == "--cfg" || a == "--lora" || a == "--step-cache-alpha") {
    // Accepted for seamless compatibility with Python H3Server CLI invocations.
    (void)require_val(i, argc, argv, a);
  } else {
    return false;
  }
  return true;
}

int cmd_serve(int argc, char** argv) {
  h3cuda::ServerOptions opts;
  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    }
    if (!parse_common_engine_arg(i, argc, argv, opts)) {
      throw std::runtime_error("Unknown serve argument: " + a);
    }
  }

  h3cuda::RenderEngine engine;
  engine.init(opts);
  h3cuda::HttpServer server(engine, opts.listen);
  server.serve_forever();
  return 0;
}

int cmd_render(int argc, char** argv) {
  h3cuda::ServerOptions opts;
  h3cuda::RenderJob job;
  bool has_frames = false;
  bool has_audio = false;
  double seconds = -1.0;

  for (int i = 2; i < argc; ++i) {
    std::string a = argv[i];
    if (a == "-h" || a == "--help") {
      print_usage();
      return 0;
    }
    if (parse_common_engine_arg(i, argc, argv, opts)) continue;

    if (a == "--prompt") {
      job.prompt = require_val(i, argc, argv, a);
    } else if (a == "--out" || a == "-o") {
      job.out = require_val(i, argc, argv, a);
    } else if (a == "--mode") {
      job.mode_hint = require_val(i, argc, argv, a);
      if (job.mode_hint == "presenter" || job.mode_hint == "ref2va") {
        opts.partition = "ref2va";
      }
    } else if (a == "--size") {
      std::string v = require_val(i, argc, argv, a);
      if (!h3cuda::parse_size_wh(v, job.width, job.height)) {
        throw std::runtime_error("Invalid --size value (expected WxH): " + v);
      }
    } else if (a == "--width") {
      job.width = std::stoi(require_val(i, argc, argv, a));
    } else if (a == "--height") {
      job.height = std::stoi(require_val(i, argc, argv, a));
    } else if (a == "--frames") {
      job.frames = std::stoi(require_val(i, argc, argv, a));
      has_frames = true;
    } else if (a == "--seconds") {
      seconds = std::stod(require_val(i, argc, argv, a));
    } else if (a == "--seed") {
      job.seed = std::stoi(require_val(i, argc, argv, a));
    } else if (a == "--audio") {
      job.audio = require_val(i, argc, argv, a);
      has_audio = true;
    } else if (a == "--crf") {
      job.crf = std::stoi(require_val(i, argc, argv, a));
    } else if (a == "--pix-fmt") {
      job.pix_fmt = require_val(i, argc, argv, a);
    } else if (a == "--first-frame") {
      job.first_frame = require_val(i, argc, argv, a);
    } else if (a == "--last-frame") {
      job.last_frame = require_val(i, argc, argv, a);
    } else if (a == "--ref" || a == "--ref-image" || a == "--ref-audio") {
      job.refs.push_back(require_val(i, argc, argv, a));
      opts.partition = "ref2va";
    } else if (a == "--option") {
      job.options.push_back(require_val(i, argc, argv, a));
    } else {
      throw std::runtime_error("Unknown render argument: " + a);
    }
  }

  if (job.prompt.empty() || job.out.empty()) {
    throw std::runtime_error("h3cuda render requires --prompt and --out");
  }
  if (!has_frames && seconds > 0.0) {
    job.frames = frames_from_seconds(seconds);
  }
  if (!has_audio && (job.mode_hint == "presenter" || job.mode_hint == "ref2va")) {
    bool has_audio_ref = false;
    for (const auto& r : job.refs) {
      if (r.ends_with(".wav") || r.ends_with(".mp3") || r.ends_with(".flac") || r.ends_with(".m4a")) {
        has_audio_ref = true;
        break;
      }
    }
    if (job.mode_hint == "presenter" && has_audio_ref) {
      job.audio = "forced";
    } else {
      job.audio = "generate";
    }
  }

  h3cuda::RenderEngine engine;
  engine.init(opts);
  h3cuda::RenderMetrics metrics = engine.render(job);
  std::cout << h3cuda::render_metrics_to_json(metrics) << "\n";
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc < 2) {
      print_usage();
      return 1;
    }
    std::string subcmd = argv[1];
    if (subcmd == "bake") return cmd_bake(argc, argv);
    if (subcmd == "serve") return cmd_serve(argc, argv);
    if (subcmd == "render") return cmd_render(argc, argv);
    if (subcmd == "-h" || subcmd == "--help") {
      print_usage();
      return 0;
    }
    std::cerr << "Unknown command: " << subcmd << "\n";
    print_usage();
    return 1;
  } catch (const std::exception& ex) {
    std::cerr << "[h3cuda] ERROR: " << ex.what() << "\n";
    return 1;
  }
}
