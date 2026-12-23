from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("zhagaramlabs/ezhuthu-64k")
print("Old vocab size:", len(tokenizer))
print("BOS token:", tokenizer.bos_token, "| EOS token:", tokenizer.eos_token)

tokenizer.add_special_tokens({"additional_special_tokens": ["<image>"]})
print("New vocab size:", len(tokenizer))
print("<image> token ID:", tokenizer.convert_tokens_to_ids("<image>"))