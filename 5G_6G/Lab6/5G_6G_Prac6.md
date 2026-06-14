## Практическое задание №6. Формула Кэмблелла для оценки интерференции

1. Получите графики зависимости среднего значения интерференции от параметров(направленности антенн α, плотностей интерферирующих устройств $λ_I$) на случайно выбранном АУ используя формулу Кэмбелла при предположениях, что поле блокеров – Пуассоновское с некоторой плотностью $λ_B$, используя модель FSPL, предположив дополнительно излучаемую мощность антенны БС – 23 дБм, усиления на передаче и приеме – 10 дБ, радиус области интерференции – 1 км. Проанализируйте полученные кривые. Что происходит с интерференцией при изменении параметров и почему?

Инструкция к выполнению:
− Слайды Модуль 16 – метод моментов $E[I]$ и слайды далее.

2. Предположите, что блокеры отсутствуют ($λ_B=0$). Получите результаты и сравните с пунктом 1. Что происходит с интерференцией? Каково влияние блокеров на интерференцию?

3. Рассмотрите системы с всенаправленными антеннами. Посчитайте среднее значение интерференции и поясните полученные результаты.

## Цель работы.

Анализ воздействия направленности антенн передатчика и приемника на уровень электромагнитных помех в радиосвязи.

Ввожу необходимые библиотеки


```python
import numpy as np
from numpy import pi, cos, exp
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

from scipy.constants import speed_of_light as c
from scipy.integrate import quad
```

Создаю функции для логарифмического и линейного вычисления значений


```python
def log_scale(value):
    return 10*np.log10(value)

def lin_scale(value):
    return np.power(10, value/10)
```

Создаю функции необходимые для выполнения данной работы и построения графиков


```python
# длина волны в зависимости от частоты
def wave_length(f):
    return c / f

# мощность в зависимости от угла обзора
def p_C(angle, rxtx=False):
    result = angle / (2*pi)
    if rxtx:
        result = np.power(result, 2)
    
    return result

# усиление в зависимости от угла направления
def gain(angle):
    return 2 / (1 - cos(angle / 2))

# плотность распределения случайной величины, которая отображает наличие блокирующих объектов
def integrand(r, lambda_b, r_b):
    return exp(-lambda_b*2*r_b*r) / r

# среднее значение интерференции
def mean_interference(P_t, G_t, G_r, f, lambda_i, p_c, r_b, R, lambda_b):
    part_1 = (P_t * G_t * G_r * wave_length(f) / (8 * pi)) * lambda_i * p_c
    # Функция quad в Python вычисляет значение определённого интеграла функции при заданных пределах интегрирования.
    part_2 = quad(integrand, r_b, R, args = (lambda_b, r_b))[0]
    return part_1 * part_2
```

Задаю начальные значения


```python
# Начальные значения
alpha = np.linspace(0, 2*pi, 1000) # разные углы от наименьшего до всенаправленного
alpha_omni = np.array([2*pi]*1000) # всенаправленный угол
alpha_lambda_i = pi / 14 # определенный малый угол
lambda_i = np.linspace(0, 1, 1000) # плотность интерферирующих устройств
P_t = lin_scale(23) # излучаемая мощность антенны
R = 1000 # радиус области интерференции

# исследуемые частоты
f1 = 0.9 * (10**9)
f2 = 1.8 * (10**9)
f3 = 28 * (10**9)

# Параметры блокировщиков
r_b = 0.3 # - радиус блокаторов
lambda_b = 0.4 # - плотность блокаторов
```

Рассчитываю среднее значение интерференции для:


```python
# направленности антенны передатчика под определенным углом для f1
interference_angle_tx_900 = mean_interference(
    P_t, gain(alpha), 10,
    f1,
    np.mean(lambda_i),
    p_C(alpha), r_b, R, lambda_b)

interference_lambda_tx_900 = mean_interference(
    P_t, gain(alpha_lambda_i), 10,
    f1,
    lambda_i,
    p_C(alpha_lambda_i), r_b, R, lambda_b)
```


```python
# направленности антенны передатчика под определенным углом для f2
interference_angle_tx_1800 = mean_interference(
    P_t, gain(alpha), 10,
    f2,
    np.mean(lambda_i),
    p_C(alpha), r_b, R, lambda_b)

interference_lambda_tx_1800 = mean_interference(
    P_t, gain(alpha_lambda_i), 10,
    f2,
    lambda_i,
    p_C(alpha_lambda_i), r_b, R, lambda_b)
```


```python
# направленности антенны передатчика под определенным углом для f3
interference_angle_tx_28000 = mean_interference(
    P_t, gain(alpha), 10,
    f3,
    np.mean(lambda_i),
    p_C(alpha), r_b, R, lambda_b)

interference_lambda_tx_28000 = mean_interference(
    P_t, gain(alpha_lambda_i), 10,
    f3,
    lambda_i,
    p_C(alpha_lambda_i), r_b, R, lambda_b)
```


```python
# направленности антенны передатчика и приемника под определенным углом для f1
interference_angle_rxtx_900 = mean_interference(
    P_t, gain(alpha), gain(alpha),
    f1,
    np.mean(lambda_i),
    p_C(alpha, rxtx = True), r_b, R, lambda_b)

interference_lambda_rxtx_900 = mean_interference(
    P_t, gain(alpha_lambda_i), gain(alpha_lambda_i),
    f1,
    lambda_i,
    p_C(alpha_lambda_i, rxtx = True), r_b, R, lambda_b)
```


```python
# направленности антенны передатчика и приемника под определенным углом для f2
interference_angle_rxtx_1800 = mean_interference(
    P_t, gain(alpha), gain(alpha),
    f2,
    np.mean(lambda_i),
    p_C(alpha, rxtx = True), r_b, R, lambda_b)

interference_lambda_rxtx_1800 = mean_interference(
    P_t, gain(alpha_lambda_i), gain(alpha_lambda_i),
    f2,
    lambda_i,
    p_C(alpha_lambda_i, rxtx = True), r_b, R, lambda_b)
```


```python
# направленности антенны передатчика и приемника под определенным углом для f3
interference_angle_rxtx_28000 = mean_interference(
    P_t, gain(alpha), gain(alpha),
    f3,
    np.mean(lambda_i),
    p_C(alpha, rxtx = True), r_b, R, lambda_b)

interference_lambda_rxtx_28000 = mean_interference(
    P_t, gain(alpha_lambda_i), gain(alpha_lambda_i),
    f3,
    lambda_i,
    p_C(alpha_lambda_i, rxtx = True), r_b, R, lambda_b)
```


```python
# всенаправленность антенн для f1
interference_angle_omni_900 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f1,
    np.mean(lambda_i),
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)

interference_lambda_omni_900 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f1,
    lambda_i,
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)
```


```python
# всенаправленность антенн для f2
interference_angle_omni_1800 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f2,
    np.mean(lambda_i),
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)

interference_lambda_omni_1800 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f2,
    lambda_i,
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)
```


```python
# всенаправленность антенн для f3
interference_angle_omni_28000 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f3,
    np.mean(lambda_i),
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)

interference_lambda_omni_28000 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f3,
    lambda_i,
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)
```

Создаю графики для отображения и сравнения результатов

**В зависимости от угла направленности**


```python
# график зависимости от угла направленности для f1

plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_900), label = 'Направленность антенны передатчика')
plt.plot(alpha, log_scale(interference_angle_rxtx_900), label = 'Направленность антенны передатчика и приемника')
plt.plot(alpha, log_scale(interference_angle_omni_900), label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Зависимость от угла направленности при 900МГц')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_21_0.png)
    



```python
# график зависимости от угла направленности для f2

plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_1800), label = 'Направленность антенны передатчика')
plt.plot(alpha, log_scale(interference_angle_rxtx_1800), label = 'Направленность антенны передатчика и приемника')
plt.plot(alpha, log_scale(interference_angle_omni_1800), label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Зависимость от угла направленности при 1.8ГГц')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_22_0.png)
    



```python
# график зависимости от угла направленности для f3

plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_28000), label = 'Направленность антенны передатчика')
plt.plot(alpha, log_scale(interference_angle_rxtx_28000), label = 'Направленность антенны передатчика и приемника')
plt.plot(alpha, log_scale(interference_angle_omni_28000), label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Зависимость от угла направленности при 28ГГц')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_23_0.png)
    



```python
# Общий график
plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_900), color = 'red', label = 'Направленность антенны передатчика f1')
plt.plot(alpha, log_scale(interference_angle_rxtx_900), color = 'red', linestyle = "--", label = 'Направленность антенны передатчика и приемника f1')
plt.plot(alpha, log_scale(interference_angle_omni_900), color = 'red', linestyle = ":", label = 'Всенаправленность f1')
plt.plot(alpha, log_scale(interference_angle_tx_1800), color = 'blue', label = 'Направленность антенны передатчика f2')
plt.plot(alpha, log_scale(interference_angle_rxtx_1800), color = 'blue', linestyle = "--", label = 'Направленность антенны передатчика и приемника f2')
plt.plot(alpha, log_scale(interference_angle_omni_1800), color = 'blue', linestyle = ":", label = 'Всенаправленность f2')
plt.plot(alpha, log_scale(interference_angle_tx_28000), color = 'green', label = 'Направленность антенны передатчика f3')
plt.plot(alpha, log_scale(interference_angle_rxtx_28000), color = 'green', linestyle = "--", label = 'Направленность антенны передатчика и приемника f3')
plt.plot(alpha, log_scale(interference_angle_omni_28000), color = 'green', linestyle = ":", label = 'Всенаправленность f3')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Общий график')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_24_0.png)
    


**В зависимости от плотности интерферирующего устройства**


```python
# график зависимости от плотности интерферирующего устройства для f1

plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_900, label = 'Направленность антенны передатчика')
plt.plot(lambda_i, interference_lambda_rxtx_900, label = 'Направленность антенны передатчика и приемника')
plt.plot(lambda_i, interference_lambda_omni_900, label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('$\lambda_i$')
plt.xlim(0, 1)
plt.title('Зависимость от $\lambda_i$ при 900МГц')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_26_0.png)
    



```python
# график зависимости от плотности интерферирующего устройства для f2

plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_1800, label = 'Направленность антенны передатчика')
plt.plot(lambda_i, interference_lambda_rxtx_1800, label = 'Направленность антенны передатчика и приемника')
plt.plot(lambda_i, interference_lambda_omni_1800, label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('$\lambda_i$')
plt.xlim(0, 1)
plt.title('Зависимость от $\lambda_i$ при 1.8ГГц')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_27_0.png)
    



```python
# график зависимости от плотности интерферирующего устройства для f3

plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_28000, label = 'Направленность антенны передатчика')
plt.plot(lambda_i, interference_lambda_rxtx_28000, label = 'Направленность антенны передатчика и приемника')
plt.plot(lambda_i, interference_lambda_omni_28000, label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('$\lambda_i$')
plt.xlim(0, 1)
plt.title('Зависимость от $\lambda_i$ при 28ГГц')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_28_0.png)
    



```python
# Общий график
plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_900, color = 'red', label = 'Направленность антенны передатчика f1')
plt.plot(lambda_i, interference_lambda_rxtx_900, color = 'red', linestyle = "--", label = 'Направленность антенны передатчика и приемника f1')
plt.plot(lambda_i, interference_lambda_omni_900, color = 'red', linestyle = ":", label = 'Всенаправленность f1')
plt.plot(lambda_i, interference_lambda_tx_1800, color = 'blue', label = 'Направленность антенны передатчика f2')
plt.plot(lambda_i, interference_lambda_rxtx_1800, color = 'blue', linestyle = "--", label = 'Направленность антенны передатчика и приемника f2')
plt.plot(lambda_i, interference_lambda_omni_1800, color = 'blue', linestyle = ":", label = 'Всенаправленность f2')
plt.plot(lambda_i, interference_lambda_tx_28000, color = 'green', label = 'Направленность антенны передатчика f3')
plt.plot(lambda_i, interference_lambda_rxtx_28000, color = 'green', linestyle = "--", label = 'Направленность антенны передатчика и приемника f3')
plt.plot(lambda_i, interference_lambda_omni_28000, color = 'green', linestyle = ":", label = 'Всенаправленность f3')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 1)
plt.title('Общий график')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_29_0.png)
    



```python
# Общий график
plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_900, color = 'red', label = 'Направленность антенны передатчика f1')
plt.plot(lambda_i, interference_lambda_rxtx_900, color = 'red', linestyle = "--", label = 'Направленность антенны передатчика и приемника f1')
plt.plot(lambda_i, interference_lambda_omni_900, color = 'red', linestyle = ":", label = 'Всенаправленность f1')
plt.plot(lambda_i, interference_lambda_tx_1800, color = 'blue', label = 'Направленность антенны передатчика f2')
plt.plot(lambda_i, interference_lambda_rxtx_1800, color = 'blue', linestyle = "--", label = 'Направленность антенны передатчика и приемника f2')
plt.plot(lambda_i, interference_lambda_omni_1800, color = 'blue', linestyle = ":", label = 'Всенаправленность f2')
plt.plot(lambda_i, interference_lambda_tx_28000, color = 'green', label = 'Направленность антенны передатчика f3')
plt.plot(lambda_i, interference_lambda_rxtx_28000, color = 'green', linestyle = "--", label = 'Направленность антенны передатчика и приемника f3')
plt.plot(lambda_i, interference_lambda_omni_28000, color = 'green', linestyle = ":", label = 'Всенаправленность f3')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.ylim(0, 200)
plt.xlim(0, 0.5)
plt.title('Общий график')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_30_0.png)
    


Моделирую ситуации при отсутвии блокаторов, задавая значение плотности блокирующих устройств равным 0.


```python
lambda_b = 0
```

Запускаю все функции ещё раз с новым значением lambda_b


```python
# направленности антенны передатчика под определенным углом для f1
interference_angle_tx_900 = mean_interference(
    P_t, gain(alpha), 10,
    f1,
    np.mean(lambda_i),
    p_C(alpha), r_b, R, lambda_b)

interference_lambda_tx_900 = mean_interference(
    P_t, gain(alpha_lambda_i), 10,
    f1,
    lambda_i,
    p_C(alpha_lambda_i), r_b, R, lambda_b)
# направленности антенны передатчика под определенным углом для f2
interference_angle_tx_1800 = mean_interference(
    P_t, gain(alpha), 10,
    f2,
    np.mean(lambda_i),
    p_C(alpha), r_b, R, lambda_b)

interference_lambda_tx_1800 = mean_interference(
    P_t, gain(alpha_lambda_i), 10,
    f2,
    lambda_i,
    p_C(alpha_lambda_i), r_b, R, lambda_b)
# направленности антенны передатчика под определенным углом для f3
interference_angle_tx_28000 = mean_interference(
    P_t, gain(alpha), 10,
    f3,
    np.mean(lambda_i),
    p_C(alpha), r_b, R, lambda_b)

interference_lambda_tx_28000 = mean_interference(
    P_t, gain(alpha_lambda_i), 10,
    f3,
    lambda_i,
    p_C(alpha_lambda_i), r_b, R, lambda_b)
# направленности антенны передатчика и приемника под определенным углом для f1
interference_angle_rxtx_900 = mean_interference(
    P_t, gain(alpha), gain(alpha),
    f1,
    np.mean(lambda_i),
    p_C(alpha, rxtx = True), r_b, R, lambda_b)

interference_lambda_rxtx_900 = mean_interference(
    P_t, gain(alpha_lambda_i), gain(alpha_lambda_i),
    f1,
    lambda_i,
    p_C(alpha_lambda_i, rxtx = True), r_b, R, lambda_b)
# направленности антенны передатчика и приемника под определенным углом для f2
interference_angle_rxtx_1800 = mean_interference(
    P_t, gain(alpha), gain(alpha),
    f2,
    np.mean(lambda_i),
    p_C(alpha, rxtx = True), r_b, R, lambda_b)

interference_lambda_rxtx_1800 = mean_interference(
    P_t, gain(alpha_lambda_i), gain(alpha_lambda_i),
    f2,
    lambda_i,
    p_C(alpha_lambda_i, rxtx = True), r_b, R, lambda_b)
# направленности антенны передатчика и приемника под определенным углом для f3
interference_angle_rxtx_28000 = mean_interference(
    P_t, gain(alpha), gain(alpha),
    f3,
    np.mean(lambda_i),
    p_C(alpha, rxtx = True), r_b, R, lambda_b)

interference_lambda_rxtx_28000 = mean_interference(
    P_t, gain(alpha_lambda_i), gain(alpha_lambda_i),
    f3,
    lambda_i,
    p_C(alpha_lambda_i, rxtx = True), r_b, R, lambda_b)
# всенаправленность антенн для f1
interference_angle_omni_900 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f1,
    np.mean(lambda_i),
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)

interference_lambda_omni_900 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f1,
    lambda_i,
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)
# всенаправленность антенн для f2
interference_angle_omni_1800 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f2,
    np.mean(lambda_i),
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)

interference_lambda_omni_1800 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f2,
    lambda_i,
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)
# всенаправленность антенн для f3
interference_angle_omni_28000 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f3,
    np.mean(lambda_i),
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)

interference_lambda_omni_28000 = mean_interference(
    P_t, gain(alpha_omni), gain(alpha_omni),
    f3,
    lambda_i,
    p_C(alpha_omni, rxtx = True), r_b, R, lambda_b)
```

Аналогично прошлому разу отображаю все графики для сравнения результатов


```python
# график зависимости от угла направленности для f1

plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_900), label = 'Направленность антенны передатчика')
plt.plot(alpha, log_scale(interference_angle_rxtx_900), label = 'Направленность антенны передатчика и приемника')
plt.plot(alpha, log_scale(interference_angle_omni_900), label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Зависимость от угла направленности при 900МГц без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_36_0.png)
    



```python
# график зависимости от угла направленности для f2

plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_1800), label = 'Направленность антенны передатчика')
plt.plot(alpha, log_scale(interference_angle_rxtx_1800), label = 'Направленность антенны передатчика и приемника')
plt.plot(alpha, log_scale(interference_angle_omni_1800), label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Зависимость от угла направленности при 1.8ГГц без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_37_0.png)
    



```python
# график зависимости от угла направленности для f3

plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_28000), label = 'Направленность антенны передатчика')
plt.plot(alpha, log_scale(interference_angle_rxtx_28000), label = 'Направленность антенны передатчика и приемника')
plt.plot(alpha, log_scale(interference_angle_omni_28000), label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Зависимость от угла направленности при 28ГГц без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_38_0.png)
    



```python
# Общий график
plt.figure(figsize=(10, 8))
plt.plot(alpha, log_scale(interference_angle_tx_900), color = 'red', label = 'Направленность антенны передатчика f1')
plt.plot(alpha, log_scale(interference_angle_rxtx_900), color = 'red', linestyle = "--", label = 'Направленность антенны передатчика и приемника f1')
plt.plot(alpha, log_scale(interference_angle_omni_900), color = 'red', linestyle = ":", label = 'Всенаправленность f1')
plt.plot(alpha, log_scale(interference_angle_tx_1800), color = 'blue', label = 'Направленность антенны передатчика f2')
plt.plot(alpha, log_scale(interference_angle_rxtx_1800), color = 'blue', linestyle = "--", label = 'Направленность антенны передатчика и приемника f2')
plt.plot(alpha, log_scale(interference_angle_omni_1800), color = 'blue', linestyle = ":", label = 'Всенаправленность f2')
plt.plot(alpha, log_scale(interference_angle_tx_28000), color = 'green', label = 'Направленность антенны передатчика f3')
plt.plot(alpha, log_scale(interference_angle_rxtx_28000), color = 'green', linestyle = "--", label = 'Направленность антенны передатчика и приемника f3')
plt.plot(alpha, log_scale(interference_angle_omni_28000), color = 'green', linestyle = ":", label = 'Всенаправленность f3')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 2*pi)
plt.title('Общий график без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_39_0.png)
    



```python
# график зависимости от плотности интерферирующего устройства для f1

plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_900, label = 'Направленность антенны передатчика')
plt.plot(lambda_i, interference_lambda_rxtx_900, label = 'Направленность антенны передатчика и приемника')
plt.plot(lambda_i, interference_lambda_omni_900, label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('$\lambda_i$')
plt.xlim(0, 1)
plt.title('Зависимость от $\lambda_i$ при 900МГц без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_40_0.png)
    



```python
# график зависимости от плотности интерферирующего устройства для f2

plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_1800, label = 'Направленность антенны передатчика')
plt.plot(lambda_i, interference_lambda_rxtx_1800, label = 'Направленность антенны передатчика и приемника')
plt.plot(lambda_i, interference_lambda_omni_1800, label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('$\lambda_i$')
plt.xlim(0, 1)
plt.title('Зависимость от $\lambda_i$ при 1.8ГГц без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_41_0.png)
    



```python
# график зависимости от плотности интерферирующего устройства для f3

plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_28000, label = 'Направленность антенны передатчика')
plt.plot(lambda_i, interference_lambda_rxtx_28000, label = 'Направленность антенны передатчика и приемника')
plt.plot(lambda_i, interference_lambda_omni_28000, label = 'Всенаправленность')
plt.ylabel('$E[I]$')
plt.xlabel('$\lambda_i$')
plt.xlim(0, 1)
plt.title('Зависимость от $\lambda_i$ при 28ГГц без блокеров')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_42_0.png)
    



```python
# Общий график
plt.figure(figsize=(10, 8))
plt.plot(lambda_i, interference_lambda_tx_900, color = 'red', label = 'Направленность антенны передатчика f1')
plt.plot(lambda_i, interference_lambda_rxtx_900, color = 'red', linestyle = "--", label = 'Направленность антенны передатчика и приемника f1')
plt.plot(lambda_i, interference_lambda_omni_900, color = 'red', linestyle = ":", label = 'Всенаправленность f1')
plt.plot(lambda_i, interference_lambda_tx_1800, color = 'blue', label = 'Направленность антенны передатчика f2')
plt.plot(lambda_i, interference_lambda_rxtx_1800, color = 'blue', linestyle = "--", label = 'Направленность антенны передатчика и приемника f2')
plt.plot(lambda_i, interference_lambda_omni_1800, color = 'blue', linestyle = ":", label = 'Всенаправленность f2')
plt.plot(lambda_i, interference_lambda_tx_28000, color = 'green', label = 'Направленность антенны передатчика f3')
plt.plot(lambda_i, interference_lambda_rxtx_28000, color = 'green', linestyle = "--", label = 'Направленность антенны передатчика и приемника f3')
plt.plot(lambda_i, interference_lambda_omni_28000, color = 'green', linestyle = ":", label = 'Всенаправленность f3')
plt.ylabel('$E[I]$')
plt.xlabel('угол')
plt.xlim(0, 1)
plt.title('Общий график')
plt.grid()
plt.legend()
plt.plot()
plt.show()
```


    
![png](output_43_0.png)
    


## Вывод.
Использование направленных антенн как на передатчике, так и на приемнике позволяет существенно снизить уровень помех по сравнению с использованием направленных антенн только на одном из устройств или всенаправленных антенн. Это подтверждает гипотезу о том, что направленная передача и прием сигналов способствуют более качественной и надежной радиосвязи.
