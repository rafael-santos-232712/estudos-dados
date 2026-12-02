"""Lista de exercícios de Python — fundamentos (funções, laços, validação de entrada)."""

# ============================================================
# Questão 01
# ============================================================




def peso_ideal_homem(h):
    return format((72.7 * h) - 58, ".2f")

def peso_ideal_mulher(h):
    return format((62.1 * h) - 44.7, ".2f")


altura = float(input("Digite a altura: "))
sexo = input("Digite o sexo (M/F): ").upper()

if sexo == "M":
    print("Peso ideal:", peso_ideal_homem(altura))
elif sexo == "F":
    print("Peso ideal:", peso_ideal_mulher(altura))
else:
    print("Sexo inválido!")




# ============================================================
# Questão 02
# ============================================================


def converter_fahrenheit_para_celsius(f):
    return 5 * ((f - 32) / 9)

f = 32  

if f < 0:
    print("Erro: a temperatura em Fahrenheit não pode ser negativa!")
else:
    celsius = converter_fahrenheit_para_celsius(f)
    print("Temperatura em Celsius:", format(celsius, ".2f"))


# ============================================================
# Questão 03
# ============================================================


def validar_nome(nome):
    return len(nome) > 3


def validar_idade(idade):
    return 0 <= idade <= 150


def validar_salario(salario):
    return salario > 0


def validar_sexo(sexo):
    return sexo.lower() in ['f', 'm']


def validar_estado_civil(estado):
    return estado.lower() in ['s', 'c', 'v', 'd']


while True:
    nome = input("Digite o nome: ")
    if validar_nome(nome):
        break
    else:
        print("Nome deve ter mais de 3 caracteres.")


while True:
    idade = int(input("Digite a idade: "))
    if validar_idade(idade):
        break
    else:
        print("Idade deve estar entre 0 e 150.")


while True:
    salario = float(input("Digite o salário: "))
    if validar_salario(salario):
        break
    else:
        print("Salário deve ser maior que zero.")


while True:
    sexo = input("Digite o sexo (f/m): ")
    if validar_sexo(sexo):
        break
    else:
        print("Sexo deve ser 'f' ou 'm'.")


while True:
    estado = input("Digite o estado civil (s/c/v/d): ")
    if validar_estado_civil(estado):
        break
    else:
        print("Estado civil deve ser 's', 'c', 'v' ou 'd'.")


print("\nDados válidos cadastrados com sucesso!")


# ============================================================
# Questão 04
# ============================================================

lista = [1, 2, 3, 4, 5, 6, 7, 8, 10]

maior = lista[0]
soma = 0

for numero in lista:
    soma += numero
    if numero > maior:
        maior = numero

print("Maior valor:", maior)
print("Soma dos valores:", soma)
