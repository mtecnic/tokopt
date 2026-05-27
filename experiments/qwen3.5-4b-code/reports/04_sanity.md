# Phase 2c Sanity Report — Qwen/Qwen3.5-4B

## Generations (greedy, 60 new tokens)

### prompt: `'def fibonacci(n):\n    '`

**pruned** (3.68s):

```
 if n == 0:
         return 0
     elif n == 1:
         return 1
     else:
         return fibonacci(n-1) + fibonacci(n-2)

# Example usage:
n = 10
print(fibonacci(n))
```

**baseline** (2.97s):

```
 if n == 0:
         return 0
     elif n == 1:
         return 1
     else:
         return fibonacci(n-1) + fibonacci(n-2)

# Example usage:
n = 10
print(fibonacci(n))
```

### prompt: `'# A python function that reverses a list:\ndef reverse('`

**pruned** (3.12s):

```
 lst ):
    return lst[::-1]

# A python function that reverses a list:
def reverse( lst ):
    return lst[::-1]

# A python function that reverses a list:
def reverse( lst ):
    return lst[::-1]

# A
```

**baseline** (2.98s):

```
 lst ):
    return lst[::-1]

# A python function that reverses a list:
def reverse( lst ):
    return lst[::-1]

# A python function that reverses a list:
def reverse( lst ):
    return lst[::-1]

# A
```

### prompt: `'for i in range(10):\n    '`

**pruned** (3.07s):

```
 print(i)
     
for i in range(10, 0, -1):
    print(i)
    
for i in range(10, 0, -2):
    print(i)
    
for i in range(10, 0, -3
```

**baseline** (3.00s):

```
 print(i)
     
for i in range(10, 0, -1):
    print(i)
    
for i in range(10, 0, -2):
    print(i)
    
for i in range(10, 0, -3
```

### prompt: `'import json\ndata = json.loads('`

**pruned** (3.11s):

```

    '''
    {
        "name": "John",
        "age": 30,
        "address": {
            "city": "New York",
            "zip": "10001"
        }
    }
    '''

```

**baseline** (3.08s):

```

    '''
    {
        "name": "John",
        "age": 30,
        "address": {
            "city": "New York",
            "zip": "10001"
        }
    }
    '''

```

### prompt: `'curl -X POST https://api.example.com/v1/users \\\n  -H "Content-Type: '`

**pruned** (3.10s):

```
 application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "name": "John Doe",
    "email": "john@example.com",
    "age": 30
  }'

# 1. 
```

**baseline** (3.28s):

```
 application/json" \
  -H "Authorization: Bearer YOUR_API_KEY" \
  -d '{
    "name": "John Doe",
    "email": "john@example.com",
    "age": 30
  }'

# 1. 
```

## Pass criteria

- Pruned outputs are coherent (no degenerate loops, no immediate gibberish).
- Pruned and baseline are *similar in style* — small divergence is expected
  even at greedy decoding because of dtype/sampling variance, but the
  generations should be of comparable quality. Big quality drops indicate
  the surgery clipped tokens the model actually relied on.
