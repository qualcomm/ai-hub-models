# ---------------------------------------------------------------------
# Copyright (c) 2025 Qualcomm Technologies, Inc. and/or its subsidiaries.
# SPDX-License-Identifier: BSD-3-Clause
# ---------------------------------------------------------------------

import numpy as np
import soundfile
import torch

from qai_hub_models.models.zipformer.app import (
    ZipformerApp,
    create_streaming_feature_extractor,
    streaming_greedy_search,
)
from qai_hub_models.models.zipformer.demo import load_demo_audio
from qai_hub_models.models.zipformer.demo import main as demo_main
from qai_hub_models.models.zipformer.external_repos.icefall.egs.librispeech.ASR.pruned_transducer_stateless7_streaming.zipformer import (
    RelPositionMultiheadAttention,
)
from qai_hub_models.models.zipformer.model import HfZipformer
from qai_hub_models.models.zipformer.model_adaption import (
    QcRelPositionMultiheadAttention,
)


class _ExportableAttention(QcRelPositionMultiheadAttention):
    def forward(
        self,
        x: torch.Tensor,
        pos_emb: torch.Tensor,
        cached_key: torch.Tensor,
        cached_val: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        return self.streaming_forward(x, pos_emb, cached_key, cached_val)


def test_streaming_attention_export() -> None:
    with torch.random.fork_rng(), torch.no_grad():
        torch.manual_seed(0)
        seq_len, batch_size, num_heads = 16, 1, 2
        embed_dim = attention_dim = 32
        left_context_len = 4 * seq_len
        upstream = RelPositionMultiheadAttention(
            embed_dim, attention_dim, num_heads, pos_dim=4
        ).eval()
        adapted = _ExportableAttention(upstream).eval()
        pos_emb = torch.randn(1, 2 * seq_len - 1 + left_context_len, embed_dim)
        adapted.register_buffer("pos_emb", upstream.linear_pos(pos_emb))
        x = torch.randn(seq_len, batch_size, embed_dim)
        cached_key = torch.randn(left_context_len, batch_size, attention_dim)
        cached_val = torch.randn(left_context_len, batch_size, attention_dim // 2)
        program = torch.export.export(adapted, (x, pos_emb, cached_key, cached_val))
        targets = [node.target for node in program.graph.nodes]
        assert torch.ops.aten.gather.default in targets
        assert torch.ops.aten.as_strided.default not in targets
        exported = program.module()
        upstream_state = (cached_key.clone(), cached_val.clone())
        adapted_state = (cached_key.clone(), cached_val.clone())
        exported_state = (cached_key.clone(), cached_val.clone())
        for _ in range(3):
            x = torch.randn_like(x)
            expected = upstream.streaming_forward(x, pos_emb, *upstream_state)
            actual = adapted(x, pos_emb, *adapted_state)
            exported_actual = exported(x, pos_emb, *exported_state)
            for reference, eager, captured in zip(
                expected, actual, exported_actual, strict=True
            ):
                torch.testing.assert_close(eager, reference)
                torch.testing.assert_close(captured, eager, rtol=0, atol=0)
            upstream_state = (expected[2], expected[3])
            adapted_state = (actual[2], actual[3])
            exported_state = (exported_actual[2], exported_actual[3])


def test_demo() -> None:
    demo_main(is_test=True)


def test_transcribe() -> None:
    """
    Test that ZipformerApp produces end to end transcription results that
    match the original model.
    """
    model = HfZipformer.from_pretrained()
    app = ZipformerApp(model.encoder, model.decoder, model.joiner, model)
    audio, sample_rate = soundfile.read(load_demo_audio())
    transcription_app = app.transcribe(audio, sample_rate)

    online_fbank = create_streaming_feature_extractor()  # 100 frames / s
    online_fbank.accept_waveform(sampling_rate=sample_rate, waveform=audio)
    frames_ = np.array(
        [online_fbank.get_frame(i) for i in range(online_fbank.num_frames_ready)]
    )
    frames = torch.tensor(frames_, dtype=torch.float32).unsqueeze(0)  # (1, len, 80)
    # tokens = self.transcribe_tokens(audio, audio_sample_rate)
    origin_fpm = {
        "encoder": model.encoder,
        "decoder": model.decoder,
        "joiner": model.joiner,
    }
    text = streaming_greedy_search(model, origin_fpm, frames)
    print(transcription_app, text)
    assert transcription_app == text
