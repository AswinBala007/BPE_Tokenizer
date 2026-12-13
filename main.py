from BpeTokenizer import BasicTokenizer
from termcolor import colored

BOLD_GREEN = "\033[1;32m"
RESET = "\033[0m"

with open('text.txt', 'r') as file:
    content = file.read()

tokenizer = BasicTokenizer()
tokenizer.train(content, vocab_size=1000, verbose=False)

test = "Hello, this is a test string to check the tokenizer's encoding and decoding functionality."
encoded = tokenizer.encode(test)
decoded = tokenizer.decode(encoded)

print("Encoded:\n", encoded)
print("_" * 114)
print("Decoded:\n", decoded)
print("_" * 114)

#check if the decoded text matches the original content
# if decoded == test:
#     print(colored("Success: Decoded text matches the original content.", "green", attrs=["bold"]))

#check if the decoded text matches the original content
if decoded == test:
    print(BOLD_GREEN + "Success: Decoded text matches the original content." + RESET)