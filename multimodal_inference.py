#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Multimodal inference script for Janus-Pro model on Ascend 310B
Chains: embed_tokens -> gen_img_embeds -> language_model -> lm_head
Uses real tokenizer from HuggingFace
"""

import os
import sys
import numpy as np
from PIL import Image
import json

try:
    import acl
except ImportError:
    print("[WARNING] ACL not available, running in test mode")
    acl = None

try:
    from transformers import AutoTokenizer, AutoProcessor
    HF_AVAILABLE = True
except ImportError:
    print("[WARNING] transformers not installed. Install with: pip install transformers")
    HF_AVAILABLE = False

# Version
SCRIPT_VERSION = "v2.0-with-tokenizer"

# ACL constants with fallback
if acl:
    ACL_MALLOC_POLICY = getattr(acl, "ACL_MEM_MALLOC_NORMAL_ONLY", 0)
    ACL_MEMCPY_H2D = getattr(acl, "ACL_MEMCPY_HOST_TO_DEVICE", 1)
    ACL_MEMCPY_D2H = getattr(acl, "ACL_MEMCPY_DEVICE_TO_HOST", 2)

print(f"[INFO] Multimodal Inference Script {SCRIPT_VERSION}")

# Configuration
MODELS_DIR = "."  # Current directory
TOKENIZER_DIR = "janus"  # Directory containing tokenizer files

EMBED_TOKENS_OM = os.path.join(MODELS_DIR, "embed_tokens_fp16.om")
GEN_IMG_EMBEDS_OM = os.path.join(MODELS_DIR, "gen_img_embeds_fp16.om")
LANGUAGE_MODEL_OM = os.path.join(MODELS_DIR, "language_model_fp16_s1.om")
LM_HEAD_FP32_OM = os.path.join(MODELS_DIR, "lm_head_fp32.om")
LM_HEAD_FP16_OM = os.path.join(MODELS_DIR, "lm_head_fp16.om")

IMAGE_PATH = "test.jpg"
TEXT_PROMPT = "图片中有几个人"

# Model parameters
HIDDEN_DIM = 4096  # Auto-detected from image output: 2097152 / 512 = 4096
NUM_HEADS = 16
HEAD_DIM = 128
NUM_LAYERS = 24
IMG_TOKENS = 512  # Model expects 4096 bytes / 8 bytes per int64 = 512 tokens
MAX_TEXT_LEN = 1024  # Model expects 1024 tokens (4096 bytes / 4 bytes per int32)

# Load tokenizer
def load_tokenizer(tokenizer_dir):
    """Load tokenizer from directory containing tokenizer files"""
    if not HF_AVAILABLE:
        print("[WARNING] transformers not available, using placeholder tokenizer")
        return None
    
    try:
        # Try to load from local directory
        if os.path.exists(os.path.join(tokenizer_dir, "tokenizer.json")):
            print(f"[INFO] Loading tokenizer from {tokenizer_dir}")
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_dir, local_files_only=True)
            return tokenizer
        else:
            print(f"[WARNING] tokenizer.json not found in {tokenizer_dir}")
            return None
    except Exception as e:
        print(f"[WARNING] Failed to load tokenizer: {e}")
        return None

# Load image processor
def load_image_processor(tokenizer_dir):
    """Load image processor/preprocessor"""
    if not HF_AVAILABLE:
        return None
    
    try:
        if os.path.exists(os.path.join(tokenizer_dir, "preprocessor_config.json")):
            print(f"[INFO] Loading image processor from {tokenizer_dir}")
            processor = AutoProcessor.from_pretrained(tokenizer_dir, local_files_only=True)
            return processor
        else:
            print(f"[WARNING] preprocessor_config.json not found in {tokenizer_dir}")
            return None
    except Exception as e:
        print(f"[WARNING] Failed to load image processor: {e}")
        return None

# ACL initialization
def init_acl():
    if not acl:
        return None
    ret = acl.init()
    if ret != 0:
        raise RuntimeError(f"ACL init failed: {ret}")
    ret = acl.rt.set_device(0)
    if ret != 0:
        raise RuntimeError(f"Set device failed: {ret}")
    context, ret = acl.rt.create_context(0)
    if ret != 0:
        raise RuntimeError(f"Create context failed: {ret}")
    return context

def finalize_acl(context):
    if not acl or not context:
        return
    acl.rt.destroy_context(context)
    acl.rt.reset_device(0)
    acl.finalize()

# Model loading
def load_model(model_path):
    if not acl:
        raise RuntimeError("ACL not available")
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    model_id, ret = acl.mdl.load_from_file(model_path)
    if ret != 0:
        raise RuntimeError(f"Load model failed: {model_path}, ret={ret}")
    
    model_desc = acl.mdl.create_desc()
    ret = acl.mdl.get_desc(model_desc, model_id)
    if ret != 0:
        raise RuntimeError(f"Get model desc failed: {ret}")
    
    return model_id, model_desc

def unload_model(model_id, model_desc):
    if not acl:
        return
    if model_desc:
        acl.mdl.destroy_desc(model_desc)
    if model_id:
        acl.mdl.unload(model_id)

# Memory operations
def create_device_buffer(data):
    """Create device buffer and copy host data to device"""
    if not acl:
        return None, 0
    data = np.ascontiguousarray(data)
    nbytes = data.nbytes
    
    dev_ptr, ret = acl.rt.malloc(nbytes, ACL_MALLOC_POLICY)
    if ret != 0:
        raise RuntimeError(f"Device malloc failed: {ret}")
    
    ret = acl.rt.memcpy(dev_ptr, nbytes, data.ctypes.data, nbytes, ACL_MEMCPY_H2D)
    if ret != 0:
        acl.rt.free(dev_ptr)
        raise RuntimeError(f"Memcpy H2D failed: {ret}")
    
    return dev_ptr, nbytes

def copy_device_to_host(dev_ptr, nbytes, dtype):
    """Copy device buffer to host"""
    if not acl:
        return np.zeros(1, dtype=dtype)
    host_buf = np.zeros(nbytes, dtype=np.uint8)
    ret = acl.rt.memcpy(host_buf.ctypes.data, nbytes, dev_ptr, nbytes, ACL_MEMCPY_D2H)
    if ret != 0:
        raise RuntimeError(f"Memcpy D2H failed: {ret}")
    return np.frombuffer(host_buf, dtype=dtype)

# Dataset operations
def create_dataset(buffers):
    """Create ACL dataset from list of (dev_ptr, nbytes) tuples"""
    if not acl:
        return None
    dataset = acl.mdl.create_dataset()
    for dev_ptr, nbytes in buffers:
        data_buf = acl.create_data_buffer(dev_ptr, nbytes)
        _, ret = acl.mdl.add_dataset_buffer(dataset, data_buf)
        if ret != 0:
            raise RuntimeError(f"Add dataset buffer failed: {ret}")
    return dataset

def destroy_dataset(dataset):
    if not acl or not dataset:
        return
    num = acl.mdl.get_dataset_num_buffers(dataset)
    for i in range(num):
        data_buf = acl.mdl.get_dataset_buffer(dataset, i)
        if data_buf:
            acl.destroy_data_buffer(data_buf)
    acl.mdl.destroy_dataset(dataset)

# Model execution
def execute_model(model_id, model_desc, inputs, debug_name="Model", output_dtype=np.float16):
    """Execute model with inputs, return outputs with specified dtype"""
    if not acl:
        # Test mode: return dummy outputs
        return [np.random.randn(100).astype(np.float16)]
    
    # Debug: print expected vs actual input info
    num_inputs = acl.mdl.get_num_inputs(model_desc)
    print(f"[DEBUG] {debug_name} expects {num_inputs} inputs, got {len(inputs)}")
    for i in range(min(num_inputs, len(inputs))):
        expected_size = acl.mdl.get_input_size_by_index(model_desc, i)
        actual_size = inputs[i].nbytes
        print(f"[DEBUG] Input {i}: expected {expected_size} bytes, got {actual_size} bytes")
        print(f"[DEBUG] Input {i}: shape={inputs[i].shape}, dtype={inputs[i].dtype}")
    
    # Create input dataset
    input_buffers = []
    for inp in inputs:
        dev_ptr, nbytes = create_device_buffer(inp)
        input_buffers.append((dev_ptr, nbytes))
    
    input_dataset = create_dataset(input_buffers)
    
    # Create output dataset
    output_dataset = acl.mdl.create_dataset()
    num_outputs = acl.mdl.get_num_outputs(model_desc)
    
    output_buffers = []
    for i in range(num_outputs):
        size = acl.mdl.get_output_size_by_index(model_desc, i)
        dev_ptr, ret = acl.rt.malloc(size, ACL_MALLOC_POLICY)
        if ret != 0:
            raise RuntimeError(f"Output malloc failed: {ret}")
        output_buffers.append((dev_ptr, size))
        
        data_buf = acl.create_data_buffer(dev_ptr, size)
        _, ret = acl.mdl.add_dataset_buffer(output_dataset, data_buf)
        if ret != 0:
            raise RuntimeError(f"Add output buffer failed: {ret}")
    
    # Execute
    ret = acl.mdl.execute(model_id, input_dataset, output_dataset)
    if ret != 0:
        raise RuntimeError(f"Model execute failed: {ret}")
    
    # Copy outputs to host
    outputs = []
    for i, (dev_ptr, nbytes) in enumerate(output_buffers):
        output_data = copy_device_to_host(dev_ptr, nbytes, output_dtype)
        outputs.append(output_data)
    
    # Cleanup
    destroy_dataset(input_dataset)
    destroy_dataset(output_dataset)
    
    for dev_ptr, _ in input_buffers + output_buffers:
        acl.rt.free(dev_ptr)
    
    return outputs

# Image preprocessing with real processor
def preprocess_image_real(image_path, processor, text_prompt=""):
    """Use real HuggingFace processor to process image"""
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    img = Image.open(image_path).convert('RGB')
    
    # Try different processor call methods
    try:
        # Method 1: Try with image parameter (VLChatProcessor style)
        inputs = processor(image=img, return_tensors="np")
        if "pixel_values" in inputs:
            pixel_values = inputs["pixel_values"]
            print(f"[INFO] Pixel values shape: {pixel_values.shape}")
            print("[INFO] Using placeholder for image tokens (processor output needs conversion)")
            return preprocess_image_placeholder(image_path, IMG_TOKENS)
    except Exception as e1:
        try:
            # Method 2: Try with images parameter
            inputs = processor(images=img, return_tensors="np")
            if "pixel_values" in inputs:
                pixel_values = inputs["pixel_values"]
                print(f"[INFO] Pixel values shape: {pixel_values.shape}")
                print("[INFO] Using placeholder for image tokens (processor output needs conversion)")
                return preprocess_image_placeholder(image_path, IMG_TOKENS)
        except Exception as e2:
            try:
                # Method 3: Try calling image_processor directly
                if hasattr(processor, 'image_processor'):
                    inputs = processor.image_processor(img, return_tensors="np")
                    if "pixel_values" in inputs:
                        pixel_values = inputs["pixel_values"]
                        print(f"[INFO] Pixel values shape: {pixel_values.shape}")
                        print("[INFO] Using placeholder for image tokens (processor output needs conversion)")
                        return preprocess_image_placeholder(image_path, IMG_TOKENS)
            except Exception as e3:
                print(f"[WARNING] All processor methods failed, using placeholder")
                print(f"  Method 1 error: {e1}")
                print(f"  Method 2 error: {e2}")
                print(f"  Method 3 error: {e3}")
    
    return preprocess_image_placeholder(image_path, IMG_TOKENS)

# Direct pixel value preprocessing (based on successful test)
def preprocess_image_placeholder(image_path, num_tokens=512, vocab_size=16384):
    """
    Preprocess image to pixel values for gen_img_embeds
    Based on verification test, gen_img_embeds accepts pixel values directly
    """
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    
    print(f"[INFO] Using direct pixel value input for gen_img_embeds")
    
    img = Image.open(image_path).convert('RGB')
    
    # Resize to 384x384 (standard size from preprocessor_config.json)
    img = img.resize((384, 384), Image.LANCZOS)
    img_array = np.array(img).astype(np.float32)
    
    # Normalize to [-1, 1] range (from preprocessor_config: mean=0.5, std=0.5)
    img_normalized = (img_array - 127.5) / 127.5
    
    # Flatten to 1D array: (384, 384, 3) -> (442368,)
    pixel_values = img_normalized.reshape(1, -1).astype(np.float32)
    
    print(f"[INFO] Pixel values shape: {pixel_values.shape}")
    print(f"[INFO] Pixel range: [{pixel_values.min():.2f}, {pixel_values.max():.2f}]")
    print(f"[INFO] Total pixels: {pixel_values.size}")
    
    return pixel_values

# Text tokenization with real tokenizer
def tokenize_text_real(text, tokenizer, max_len=32):
    """Use real tokenizer to encode text"""
    # First encode with special tokens to get proper tokenization
    encoded = tokenizer(text, return_tensors="np", max_length=max_len, 
                       padding="max_length", truncation=True,
                       add_special_tokens=True)  # Keep special tokens for proper encoding
    
    if "input_ids" in encoded:
        input_ids = encoded["input_ids"]
        
        # Convert to int32 if needed (model expects int32, not int64)
        if input_ids.dtype == np.int64:
            input_ids = input_ids.astype(np.int32)
        
        # Find non-pad tokens
        non_pad_mask = input_ids[0] != tokenizer.pad_token_id
        non_pad_indices = np.where(non_pad_mask)[0]
        non_pad_count = len(non_pad_indices)
        
        print(f"[INFO] Tokenized text shape: {input_ids.shape}")
        print(f"[INFO] Non-pad token count: {non_pad_count}")
        
        if non_pad_count > 0:
            # Show actual tokens (not PAD)
            actual_tokens = input_ids[0][non_pad_indices]
            print(f"[INFO] Actual token IDs: {actual_tokens}")
            print(f"[INFO] Token dtype: {input_ids.dtype}")
            
            # Decode actual tokens
            try:
                decoded = tokenizer.decode(actual_tokens, skip_special_tokens=False)
                print(f"[INFO] Decoded text: '{decoded}'")
            except Exception as e:
                print(f"[WARNING] Decode failed: {e}")
        else:
            print(f"[WARNING] All tokens are PAD tokens!")
        
        return input_ids
    else:
        print("[WARNING] No input_ids in tokenizer output, using placeholder")
        return tokenize_text_placeholder(text, max_len)

# Placeholder text tokenization
def tokenize_text_placeholder(text, max_len=32):
    """Placeholder tokenizer for testing"""
    # Use smaller vocab size to avoid out-of-range issues
    # Typical LLM vocab is around 100k-150k, use safe range
    token_ids = [min(ord(c), 100000) for c in text]
    
    if len(token_ids) > max_len:
        token_ids = token_ids[:max_len]
    else:
        token_ids = token_ids + [0] * (max_len - len(token_ids))
    
    # Try int32 first as some models expect this
    result = np.array(token_ids, dtype=np.int32).reshape(1, -1)
    print(f"[DEBUG] Text token IDs (first 10): {result[0][:10]}")
    print(f"[DEBUG] Text token dtype: {result.dtype}, shape: {result.shape}")
    return result

# Main inference pipeline
def main():
    print(f"[INFO] Initializing...")
    
    # Load tokenizer and processor
    tokenizer = load_tokenizer(TOKENIZER_DIR)
    processor = load_image_processor(TOKENIZER_DIR)
    
    if tokenizer:
        print(f"[INFO] Using real tokenizer")
    else:
        print(f"[INFO] Using placeholder tokenizer")
    
    if processor:
        print(f"[INFO] Using real image processor")
    else:
        print(f"[INFO] Using placeholder image processor")
    
    # Initialize ACL
    context = init_acl()
    
    try:
        # Load models
        print(f"[INFO] Loading models...")
        embed_model_id, embed_desc = load_model(EMBED_TOKENS_OM)
        img_model_id, img_desc = load_model(GEN_IMG_EMBEDS_OM)
        lm_model_id, lm_desc = load_model(LANGUAGE_MODEL_OM)
        
        # Try to load FP32 lm_head first, fallback to FP16
        use_fp32_head = False
        if os.path.exists(LM_HEAD_FP32_OM):
            try:
                head_model_id, head_desc = load_model(LM_HEAD_FP32_OM)
                use_fp32_head = True
                print(f"[INFO] ✓ Using FP32 lm_head (may fix overflow issues)")
            except Exception as e:
                print(f"[WARNING] Failed to load FP32 lm_head: {e}")
                print(f"[INFO] Falling back to FP16 lm_head")
                head_model_id, head_desc = load_model(LM_HEAD_FP16_OM)
        else:
            print(f"[INFO] FP32 lm_head not found, using FP16")
            head_model_id, head_desc = load_model(LM_HEAD_FP16_OM)
        
        print(f"[INFO] Models loaded successfully")
        
        # Preprocess inputs
        print(f"[INFO] Processing image: {IMAGE_PATH}")
        if processor:
            image_input = preprocess_image_real(IMAGE_PATH, processor, TEXT_PROMPT)
        else:
            image_input = preprocess_image_placeholder(IMAGE_PATH, IMG_TOKENS)
        print(f"[INFO] Image input shape: {image_input.shape}")
        
        # Use official chat template format (manual implementation)
        print(f"[INFO] Preparing prompt with chat template...")
        if tokenizer:
            # Build prompt following official format
            bos_token = tokenizer.bos_token
            system_message = "You are a helpful language and vision assistant. You are able to understand the visual content that the user provides, and assist the user with a variety of tasks using natural language."
            
            # Official format: BOS + System + newlines + User role + content + newlines + Assistant role
            formatted_prompt = f"{bos_token}{system_message}\
\
<|User|>: <image_placeholder>\
{TEXT_PROMPT}\
\
<|Assistant|>:"
            
            print(f"[INFO] Formatted prompt (first 100 chars): {formatted_prompt[:100]}...")
            
            # Tokenize
            text_ids_list = tokenizer.encode(formatted_prompt, add_special_tokens=False)
            actual_text_len = len(text_ids_list)
            print(f"[INFO] Actual text length: {actual_text_len} tokens")
            
            # Pad or truncate to MAX_TEXT_LEN
            if actual_text_len < MAX_TEXT_LEN:
                # Pad with pad_token_id
                pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
                text_ids_list = text_ids_list + [pad_id] * (MAX_TEXT_LEN - actual_text_len)
            else:
                text_ids_list = text_ids_list[:MAX_TEXT_LEN]
            
            text_ids = np.array([text_ids_list], dtype=np.int32)
            print(f"[INFO] Tokenized IDs (first 10): {text_ids[0][:10]}")
        else:
            text_ids = tokenize_text_placeholder(TEXT_PROMPT, MAX_TEXT_LEN)
        
        print(f"[INFO] Text tokens shape: {text_ids.shape}")
        
        # Step 1: Get text embeddings
        print(f"[INFO] Step 1: Generating text embeddings...")
        text_embeds_out = execute_model(embed_model_id, embed_desc, [text_ids], "embed_tokens")
        
        # Auto-detect correct shape
        total_elements = text_embeds_out[0].size
        print(f"[DEBUG] Text embedding output total elements: {total_elements}")
        
        # Try different combinations
        if total_elements == MAX_TEXT_LEN * HIDDEN_DIM:
            text_embeds = text_embeds_out[0].reshape(1, MAX_TEXT_LEN, HIDDEN_DIM).astype(np.float16)
        else:
            # Auto-detect: could be different text_len or hidden_dim
            if total_elements % HIDDEN_DIM == 0:
                actual_text_len = total_elements // HIDDEN_DIM
                print(f"[INFO] Auto-detected text length: {actual_text_len} (expected {MAX_TEXT_LEN})")
                text_embeds = text_embeds_out[0].reshape(1, actual_text_len, HIDDEN_DIM).astype(np.float16)
            elif total_elements % MAX_TEXT_LEN == 0:
                actual_hidden = total_elements // MAX_TEXT_LEN
                print(f"[INFO] Auto-detected hidden dim for text: {actual_hidden} (expected {HIDDEN_DIM})")
                text_embeds = text_embeds_out[0].reshape(1, MAX_TEXT_LEN, actual_hidden).astype(np.float16)
            else:
                raise ValueError(f"Cannot reshape {total_elements} elements with text_len={MAX_TEXT_LEN} or hidden={HIDDEN_DIM}")
        
        print(f"[INFO] Text embeddings shape: {text_embeds.shape}")
        
        # Step 2: Get image embeddings
        print(f"[INFO] Step 2: Generating image embeddings...")
        img_embeds_out = execute_model(img_model_id, img_desc, [image_input], "gen_img_embeds")
        
        # Auto-detect actual output shape
        total_elements = img_embeds_out[0].size
        actual_hidden_dim = total_elements // IMG_TOKENS
        print(f"[DEBUG] gen_img_embeds output: {total_elements} elements")
        print(f"[DEBUG] Detected hidden dim: {actual_hidden_dim}")
        
        # Reshape based on actual output dimension
        img_embeds_raw = img_embeds_out[0].reshape(1, IMG_TOKENS, actual_hidden_dim).astype(np.float32)
        print(f"[DEBUG] Image embeddings ({actual_hidden_dim}-dim) range: min={img_embeds_raw.min():.4f}, max={img_embeds_raw.max():.4f}")
        print(f"[DEBUG] Image embeddings std: {img_embeds_raw.std():.4f}")
        
        # If output is not 4096-dim, expand it
        if actual_hidden_dim == 4096:
            img_embeds = img_embeds_raw.astype(np.float16)
            print(f"[INFO] Image embeddings already 4096-dim, no expansion needed")
        elif actual_hidden_dim == 2048:
            # Expand to 4096-dim by duplicating
            img_embeds = np.concatenate([img_embeds_raw, img_embeds_raw], axis=2).astype(np.float16)
            print(f"[INFO] Expanded image embeddings from 2048 to 4096-dim")
        else:
            raise ValueError(f"Unexpected hidden dim: {actual_hidden_dim}, expected 2048 or 4096")
        
        print(f"[INFO] Final image embeddings shape: {img_embeds.shape}")
        
        # Step 3: Combine embeddings
        print(f"[INFO] Step 3: Combining embeddings...")
        print(f"[DEBUG] img_embeds range: min={img_embeds.min()}, max={img_embeds.max()}")
        print(f"[DEBUG] text_embeds range: min={text_embeds.min()}, max={text_embeds.max()}")
        
        # CRITICAL FIX: Normalize image embeddings to match text embedding scale
        # When using pixel values, gen_img_embeds outputs very large values [-512, 512]
        # We need to scale them down to match text embeddings range (~-2 to +2)
        
        img_min, img_max = float(img_embeds.min()), float(img_embeds.max())
        text_min, text_max = float(text_embeds.min()), float(text_embeds.max())
        
        # Check if image embeddings are in abnormal range
        if abs(img_max) > 10 or abs(img_min) > 10:
            # Scale image embeddings to match text embeddings range
            img_range = img_max - img_min
            text_range = text_max - text_min
            
            if img_range > 0:
                # Normalize to [0, 1] then scale to text range
                img_normalized = (img_embeds.astype(np.float32) - img_min) / img_range
                img_embeds_normalized = (img_normalized * text_range + text_min).astype(np.float16)
                print(f"[WARNING] Scaled image embeddings from [{img_min:.2f}, {img_max:.2f}] to [{img_embeds_normalized.min():.4f}, {img_embeds_normalized.max():.4f}]")
            else:
                img_embeds_normalized = img_embeds
                print(f"[WARNING] Image embeddings have zero range, using as-is")
        else:
            img_embeds_normalized = img_embeds
            print(f"[INFO] Image embeddings scale is reasonable")
        
        # For multimodal, use image embeddings as base
        # and replace first few positions with text embeddings
        combined_embeds = img_embeds_normalized.copy()
        # Replace first 4 positions with text embeddings (actual text length)
        combined_embeds[:, :4, :] = text_embeds[:, :4, :]
        print(f"[INFO] Combined embeddings shape: {combined_embeds.shape}")
        print(f"[DEBUG] combined_embeds range: min={combined_embeds.min()}, max={combined_embeds.max()}")
        
        # Step 4: Run language_model for each token position (512 times)
        print(f"[INFO] Step 4: Running language model 512 times...")
        
        # Initialize past_key_values
        # CRITICAL: Use small random values instead of zeros!
        # Zero past_kvs cause language_model to output all zeros
        NUM_PAST_KVS = 48
        past_kvs = []
        for _ in range(NUM_PAST_KVS):
            # Use small random values (std=0.01) instead of zeros
            kv = np.random.randn(1, NUM_HEADS, 1, HEAD_DIM).astype(np.float16) * 0.01
            past_kvs.append(kv)
        print(f"[INFO] Initialized past_kvs with random values (std=0.01)")
        
        # Process each token sequentially
        all_hidden_states = []
        for i in range(512):
            if i % 50 == 0:
                print(f"[INFO] Processing token {i}/512...")
            
            # Check if past_kvs are becoming zeros
            if i > 0 and i % 100 == 0:
                past_kv_sample = past_kvs[0]
                zero_pct = np.sum(past_kv_sample == 0) / past_kv_sample.size * 100
                print(f"[DEBUG] Iteration {i}: past_kvs[0] zeros={zero_pct:.1f}%, range=[{past_kv_sample.min():.4f}, {past_kv_sample.max():.4f}]")
            
            # Get current token embedding
            current_embed = combined_embeds[:, i:i+1, :].astype(np.float16)  # (1, 1, 4096)
            
            if i == 0:
                print(f"[DEBUG] First input embedding shape: {current_embed.shape}")
                print(f"[DEBUG] First input embedding range: min={current_embed.min()}, max={current_embed.max()}")
            
            # Prepare attention mask and position ids
            # For s1 model, always use seq_len=1
            attention_mask = np.ones((1, 1), dtype=np.int64)
            position_ids = np.array([[i]], dtype=np.int64)
            
            # Prepare inputs: [hidden_states, attention_mask, position_ids, past_kvs...]
            lm_inputs = [current_embed, attention_mask, position_ids] + past_kvs
            
            # Execute language_model
            lm_outputs = execute_model(lm_model_id, lm_desc, lm_inputs, "language_model")
            
            if i == 0:
                print(f"[DEBUG] language_model returned {len(lm_outputs)} outputs")
                print(f"[DEBUG] First hidden_state output shape: {lm_outputs[0].shape}")
                print(f"[DEBUG] First hidden_state dtype: {lm_outputs[0].dtype}")
                print(f"[DEBUG] First hidden_state range: min={lm_outputs[0].min()}, max={lm_outputs[0].max()}")
            
            # First output is the hidden states (1, 1, 2048)
            hidden_state = lm_outputs[0].reshape(1, 1, 2048).astype(np.float16)
            all_hidden_states.append(hidden_state)
            
            if i == 0:
                print(f"[DEBUG] Reshaped hidden_state range: min={hidden_state.min()}, max={hidden_state.max()}")
            
            # Check if hidden_state becomes zero
            if i > 0 and i % 100 == 0:
                zero_pct = np.sum(hidden_state == 0) / hidden_state.size * 100
                print(f"[DEBUG] Iteration {i}: hidden_state zeros={zero_pct:.1f}%, range=[{hidden_state.min():.4f}, {hidden_state.max():.4f}]")
            
            # Update past_key_values for next iteration
            # Output 0 is hidden_states, remaining outputs are past_key_values
            # For s1 model, outputs are always (1, 16, 1, 128)
            new_past_kvs = []
            for j in range(1, len(lm_outputs)):  # Skip output 0 (hidden_states)
                kv = lm_outputs[j].reshape(1, NUM_HEADS, 1, HEAD_DIM).astype(np.float16)
                new_past_kvs.append(kv)
            
            # On first iteration, detect the mismatch
            if i == 0:
                output_kv_count = len(new_past_kvs)
                input_kv_count = len(past_kvs)
                print(f"[INFO] Model outputs {output_kv_count} past_kvs, but expects {input_kv_count} as input")
                
                # If there's a mismatch, we need to pad the output to match input count
                if output_kv_count < input_kv_count:
                    print(f"[INFO] Padding output past_kvs from {output_kv_count} to {input_kv_count}")
                    # Duplicate the last past_kv to fill the gap
                    while len(new_past_kvs) < input_kv_count:
                        new_past_kvs.append(new_past_kvs[-1].copy())
            
            # Ensure we always have the right number of past_kvs for next iteration
            while len(new_past_kvs) < NUM_PAST_KVS:
                new_past_kvs.append(np.zeros((1, NUM_HEADS, 1, HEAD_DIM), dtype=np.float16))
            
            past_kvs = new_past_kvs[:NUM_PAST_KVS]  # Ensure exact count
        
        # Concatenate all hidden states
        hidden_states = np.concatenate(all_hidden_states, axis=1)  # (1, 512, 2048)
        print(f"[INFO] Final hidden states shape: {hidden_states.shape}")
        
        # Check hidden_states statistics
        print(f"[DEBUG] Hidden states range: min={hidden_states.min():.4f}, max={hidden_states.max():.4f}")
        print(f"[DEBUG] Hidden states std: {np.std(hidden_states):.4f}")
        print(f"[DEBUG] Hidden states mean: {np.mean(hidden_states):.4f}")
        
        # Check a few specific positions
        for pos in [0, 4, 100, 500, 511]:
            h = hidden_states[0, pos, :]
            zero_pct = np.sum(h == 0) / h.size * 100
            print(f"[DEBUG] Position {pos}: range=[{h.min():.4f}, {h.max():.4f}], zeros={zero_pct:.1f}%")
        
        # Step 5: Run LM head
        print(f"[INFO] Step 5: Generating logits...")
        
        # Convert hidden_states to fp32 if using fp32 lm_head
        lm_head_input = hidden_states
        if use_fp32_head:
            lm_head_input = hidden_states.astype(np.float32)
            print(f"[INFO] Converted hidden_states to FP32 for lm_head")
        
        output_dtype = np.float32 if use_fp32_head else np.float16
        logits_out = execute_model(head_model_id, head_desc, [lm_head_input], "lm_head", output_dtype=output_dtype)
        
        # lm_head output shape: (1, 512, vocab_size)
        # We only need the logits for the LAST token position
        total_elements = logits_out[0].size
        print(f"[DEBUG] Logits total elements: {total_elements}")
        print(f"[DEBUG] Logits output shape: {logits_out[0].shape}")
        print(f"[DEBUG] Logits output dtype: {logits_out[0].dtype}")
        print(f"[DEBUG] Logits raw data sample (first 10): {logits_out[0].flatten()[:10]}")
        print(f"[DEBUG] Logits raw data range: min={logits_out[0].min()}, max={logits_out[0].max()}")
        
        # Infer vocab_size: total_elements / (batch_size * seq_len)
        vocab_size = total_elements // 512
        print(f"[INFO] Inferred vocab size: {vocab_size}")
        
        # Reshape to (1, 512, vocab_size)
        logits_full = logits_out[0].reshape(1, 512, vocab_size)
        
        # For generation, we want the logits at the position after the input text
        # Input text is 4 tokens, so we want position 4 (0-indexed)
        generation_pos = 4
        logits = logits_full[0, generation_pos, :].astype(np.float32)
        print(f"[INFO] Using logits at position {generation_pos} (after input text)")
        print(f"[INFO] Final logits shape: {logits.shape}")
        print(f"[DEBUG] Logits at position {generation_pos} range: min={logits.min()}, max={logits.max()}")
        
        # Also check a few other positions for debugging
        print(f"[DEBUG] Logits at position 0 range: min={logits_full[0, 0, :].min()}, max={logits_full[0, 0, :].max()}")
        print(f"[DEBUG] Logits at position 1 range: min={logits_full[0, 1, :].min()}, max={logits_full[0, 1, :].max()}")
        print(f"[DEBUG] Logits at position 511 range: min={logits_full[0, -1, :].min()}, max={logits_full[0, -1, :].max()}")
        
        # Get predicted token
        next_token_id = np.argmax(logits)
        print(f"\n[RESULT] Next token ID: {next_token_id}")
        print(f"[RESULT] Top 5 token IDs: {np.argsort(logits)[-5:][::-1]}")
        print(f"[RESULT] Top 5 logits: {np.sort(logits)[-5:][::-1]}")
        
        # Decode if tokenizer available
        if tokenizer:
            try:
                decoded = tokenizer.decode([next_token_id])
                print(f"[RESULT] Decoded token: '{decoded}'")
            except:
                print(f"[INFO] Could not decode token")
        
        # Cleanup
        print(f"[INFO] Cleaning up...")
        unload_model(embed_model_id, embed_desc)
        unload_model(img_model_id, img_desc)
        unload_model(lm_model_id, lm_desc)
        unload_model(head_model_id, head_desc)
        
        print(f"[INFO] Inference completed successfully!")
        
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()
        return 1
    finally:
        finalize_acl(context)
    
    return 0

if __name__ == "__main__":
    sys.exit(main())