from openai import OpenAI

print('Testing OpenAI client initialization...')
try:
    # Test with EMPTY string
    client = OpenAI(base_url='http://localhost:8000/v1', api_key='EMPTY')
    print('Success with EMPTY string!')
except Exception as e:
    print(f'Error with EMPTY string: {e}')

try:
    # Test with None
    client = OpenAI(base_url='http://localhost:8000/v1', api_key=None)
    print('Success with None!')
except Exception as e:
    print(f'Error with None: {e}')

try:
    # Test with actual API key format
    client = OpenAI(base_url='http://localhost:8000/v1', api_key='sk-xxxxx')
    print('Success with sk-xxxxx format!')
except Exception as e:
    print(f'Error with sk-xxxxx format: {e}')
