# Runtime design traceability

The [module guide](../docs/Design/SoftArchitecture/MG.tex) and [interface specification](../docs/Design/SoftDetailedDes/MIS.tex) describe the design. This table maps the responsibilities implemented in the local runtime. Some design modules share a Python implementation.

| Design module | Implementation | Regression tests |
| --- | --- | --- |
| M2 Conversation Management | [ConversationManager.send](translation_layer/conversation_manager.py) frames a turn and commits the answer and cache metadata. | [Conversation state](../test/test_conversation_manager.py) |
| M3 Request Control, M6 Reuse Policy, M7 Cache Handoff | [InferenceRunner.receive_prompt](translation_layer/inference_runner.py) selects a model and chooses suffix reuse, translation, or full replay. | [Inference runner](../test/test_inference_runner.py) |
| M5 Model Selection | [Router](routing/router.py) applies caller policy to a [classifier](routing/interfaces.py). The [NVIDIA adapter](adapters/nvidia_classifier.py) supplies task and complexity scores. | [Routing](../test/test_routing.py), [scoring](../test/test_classifier.py) |
| M8 Cache Compatibility, M12 Model Runtime, M13 Cache Store | [Model](models/model.py) validates cache tensors, generates tokens, and exposes the resulting cache through the [answer model contract](models/interfaces.py). | [Model replay and cache preservation](../test/test_model.py) |
| M14 Cache Mapper | [CacheMapper](translation_layer/cache_mapper.py) implements [KVCacheMapper](translation_layer/interfaces.py) for supported checkpoint pairs. | [Cache translation](../test/test_cache_mapper.py) |
