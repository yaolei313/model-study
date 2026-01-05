# bytebuddy

### 多个javaagent的问题
  若javaagent1向bootstrap classloader中添加了ClassB，并定义了Advice修改了类ClassA.method1，在method1中添加了ClassB.method1的调用。  
  此时，若有一个新的javaagent2，同样定义了Advice要修改了类ClassA.method1，由于javaagent2在后边，此时ClassA.method1已经包含ClassB.method1的调用。  
  这个时候bytebuddy 找不到 ClassB 怎么办？   

```
这是一个非常深入且具有实操性的问题。简单直接的回答是：Byte Buddy 在处理 @Advice 时确实会先解析目标类，但它对“找不到类”的处理方式取决于该类在字节码中出现的位置。

以下是详细的逻辑拆解和解决方案：

1. Byte Buddy 的工作流程：解析与应用
当你使用 @Advice 时，Byte Buddy 的执行逻辑如下：

解析目标类（Target Class）： Byte Buddy 使用 ASM 框架读取目标类（ClassA）的字节码。
解析 Advice 类： Byte Buddy 解析你定义的 Advice 类（包含 @OnMethodEnter 等注解的类）。
字节码内联（Inlining）： 这是关键点。@Advice 不像 @MethodDelegation 那样通过反射调用，它是将 Advice 类中的字节码直接复制到目标方法中。
符号引用： 在复制字节码时，如果 Advice 涉及到 ClassB.method1()，字节码中只会记录一个符号引用（即字符串形式的类名和方法名）。

2. 为什么 Javaagent2 可能会找不到 ClassB？
当 Javaagent2 尝试修改 ClassA 时，它会面临以下情况：
分析阶段（Redefinition/Rebase）： Byte Buddy 在重新解析 ClassA 时，由于 ClassA 已经被 Javaagent1 修改，其字节码中确实包含了对 ClassB 的调用。
类加载器可见性问题： * ClassA 通常由 AppClassLoader 加载。
ClassB 被 Javaagent1 注入到了 BootstrapClassLoader。
根据双亲委派模型，AppClassLoader 是可以“看见” BootstrapClassLoader 中的类的。
但是，Byte Buddy 在转换（Transformation）过程中需要一个 TypePool 来检索类信息。 如果 Javaagent2 的 TypePool 配置不当，它在尝试分析 ClassA 的现有结构（包含 ClassB 的引用）时，可能会因为无法定位 ClassB 的字节码而抛出 TypePool.Resolution.NoSuchResolutionException。

3. 解决方案：如何让 Javaagent2 “看见” ClassB
为了确保后续的 Agent 能够顺利处理已被修改的字节码，你可以采取以下几种策略：

A. 配置正确的 TypePool（最推荐）
在定义 Javaagent 时，确保 Byte Buddy 使用能够搜索到所有潜在类路径的策略。

Java

new AgentBuilder.Default()
    .with(AgentBuilder.PoolStrategy.Default.EXTENDED) // 使用扩展池策略
    // ... 其他配置
B. 忽略无法解析的类
如果 Javaagent2 的 Advice 逻辑并不真正需要知道 ClassB 的内部细节（只是作为 opaque 字节码存在），可以配置忽略策略：

Java

new AgentBuilder.Default()
    .with(AgentBuilder.DescriptionStrategy.Default.HYBRID)
    .ignore(isSynthetic()) // 忽略合成类，合成类（Synthetic Class） 是指那些由 Byte Buddy 在运行时自动生成，且在 Java 源代码中并不存在的辅助类。
    // ...
C. 确保 Javaagent2 的类路径环境
由于 ClassB 已经在 BootstrapClassLoader 中，理论上它是全局可见的。只要 Javaagent2 在寻找类定义时询问了 BootstrapClassLoader，就不会有问题。

在 Byte Buddy 中，这通常通过 ElementMatchers 和 PoolStrategy 自动处理。如果报错，通常是因为 Javaagent2 在扫描 ClassA 的方法签名或字节码指令时，尝试主动加载 ClassB 失败。

4. 关键点总结
顺序性： 字节码修改是链式的。Agent 2 看到的是 Agent 1 修改后的“最终形态”。

内联特性： Advice 是字节码复制。Agent 2 解析 ClassA 时，ClassB.method1() 的调用仅仅是常量池里的一个条目。

隔离性： 如果 ClassB 仅仅存在于 Agent 1 的私有 ClassLoader 中，Agent 2 必挂。但既然你将其添加到了 BootstrapClassLoader，那么 Agent 2 只要配置了正确的 TypeStrategy，就能够通过系统类加载器找到它。

建议： 如果你在开发中遇到了具体的 IllegalStateException 或 TypePool 异常，请检查 Javaagent2 初始化时是否指定了正确的 Instrumentation 实例，Byte Buddy 会利用它来自动定位 Bootstrap 层的类。
```

### AgentBuilder示例代码 
```
 AgentBuilder agentBuilder =
        newAgentBuilder(
                // default method graph compiler inspects the class hierarchy, we don't need it, so
                // we use a simpler and faster strategy instead
                new ByteBuddy()
                    .with(MethodGraph.Compiler.ForDeclaredMethods.INSTANCE)
                    .with(VisibilityBridgeStrategy.Default.NEVER)
                    .with(InstrumentedType.Factory.Default.FROZEN))
            .with(AgentBuilder.TypeStrategy.Default.DECORATE)
            .disableClassFormatChanges()
            .with(AgentBuilder.RedefinitionStrategy.RETRANSFORMATION)
            .with(new RedefinitionDiscoveryStrategy())
            .with(AgentBuilder.DescriptionStrategy.Default.POOL_ONLY)
            .with(AgentTooling.poolStrategy())
            .with(AgentTooling.transformListener())
            .with(AgentTooling.locationStrategy());
```

### IllegalStateException异常场景
1. TypePool 无法解析类定义（最核心原因）
   
   Byte Buddy 在修改 ClassA 时，需要对它的结构进行“扫描”。由于 Agent1 已经在 ClassA 中插入了 ClassB.method1() 的调用，Agent2 在扫描到这条指令时，会尝试寻找 ClassB 的描述。 
   报错原因： 如果 Agent2 的 TypePool（类信息池）配置得太窄（例如只扫描了当前 ClassLoader），它在处理 Agent1 留下的 ClassB 符号引用时，会因为找不到 ClassB.class 文件而进入非法状态。 
   异常表现： java.lang.IllegalStateException: Cannot resolve type description for ClassB。 

2. 堆栈映射帧（Stack Map Frames）不一致
   Java 6 之后，字节码引入了 Stack Map Frames 校验机制。

   报错原因： Agent1 修改了方法，但如果它生成的字节码导致局部变量表或操作数栈的类型在跳转点不匹配，或者 Agent1 修改后没有正确重新计算 Frame。
   Agent2 的连带责任： 当 Agent2 尝试读取这个“损坏”的类并进行再次修改时，Byte Buddy 的分析器检测到当前类的字节码流与预期的 Frame 状态不符，就会抛出异常。

   异常表现： java.lang.IllegalStateException: Unexpected remainder on the operand stack 或关于 implicit frames 的错误。

3. 字段/方法找不到（Advice 引用失效）
   如果你在 @Advice 中使用了 @FieldValue 或 @Advice.Origin。

   报错原因： 假设 Agent2 的 Advice 逻辑依赖于 ClassA 的某个原始字段，而 Agent1 在修改过程中（比如使用了 rebase 而非 redefine）重命名了该字段或改变了方法签名。
   结果： Agent2 在定位目标成员时，会发现类状态与它预期的“元数据”不匹配。

   异常表现： java.lang.IllegalStateException: Cannot locate field named ...。

### JVM 的 ClassFileTransformer 机制和DescriptionStrategy的关系
Agent 1 接收原始字节码，进行转换，返回 byte[] A。  
Agent 2 接收 byte[] A，进行转换，返回 byte[] B。  

Agent2 不是接收 byte[] A 么？若配置为POOL_ONLY就不接收了么？  

```
简短结论： 是的，JVM 确实把 byte[] A 传给了 Agent 2（这是 JVM 的硬规定）。但是，配置为 POOL_ONLY 会导致 Byte Buddy 在“构建类视图”阶段主动无视这个 byte[] A，转而去读磁盘上的“旧图纸”。

这就像是：虽然 Agent 1 已经把装修好的房子（byte[] A）交到了 Agent 2 手里，但 Agent 2 闭着眼睛，坚持拿原始的设计图纸（磁盘上的 .class）来规划改造。

详细解剖：为什么“接收了”却“没用上”？
我们需要区分两个概念：“物理输入” 和 “逻辑解析”。

1. 物理输入 (Physical Input)
JVM 的 Instrumentation 接口定义了 transformer 链条：

Java

// Agent 2 的 Transformer
public byte[] transform(..., byte[] classfileBuffer) {
    // 这里的 classfileBuffer 确实就是 Agent 1 修改后的 byte[] A
    // JVM 诚不欺我，这一步确实收到了。
}
2. 逻辑解析 (Logical Parsing - 问题的核心)
Byte Buddy 在动手修改代码之前，必须先要把这一堆二进制字节转换成一个对象模型（TypeDescription），以便理解“这个类有哪些方法？继承了谁？”。

这时候，POOL_ONLY 策略生效了：

HYBRID (默认)： Byte Buddy 会尝试用当前的输入（或者已加载的 Class 对象）来解析。如果它足够聪明，它会去解析那个 classfileBuffer (byte[] A)，从而看到 Agent 1 增加的方法。
POOL_ONLY： Byte Buddy 被强制配置为：“不要管手里拿到的二进制流，也不要管内存里的 Class 对象，一切以 ClassFileLocator（通常是 Classpath/磁盘）里找到的文件为准！”

3. 灾难发生的流程图
让我们看看配置了 POOL_ONLY 的 Agent 2 是如何“弄丢” Agent 1 的修改的：

Agent 1：在原始类中增加了方法 newMethod()。生成 byte[] A。

JVM：将 byte[] A 传给 Agent 2。

Agent 2 (POOL_ONLY)：

准备阶段：需要构建 TypeDescription。
执行策略：根据 POOL_ONLY，去磁盘查找 MyClass.class。
解析结果：磁盘上的文件没有 newMethod()。Byte Buddy 认为这个类是“原始模样”。

Agent 2 进行增强：

Byte Buddy 以“原始模样”为蓝本，应用自己的修改（比如增加 method2()）。
生成字节码：Byte Buddy 重新生成一个新的 byte[] B。因为它是基于“原始模样”生成的，Agent 1 的 newMethod() 在这个新生成的字节码里根本不存在。
结果：Agent 1 的修改被“覆盖/回滚”了。

总结
并不是 Agent 2 拒收了 byte[] A，而是它的解析策略（Strategy） 决定了它不信任或不查看传入的 byte[] A，而是偏执地相信磁盘上的静态文件。

这就是为什么在多 Agent 串联时：

第一个 Agent 可以用 POOL_ONLY（为了安全）。

后续所有的 Agent 必须具备从“字节流”解析的能力（通常通过 HYBRID 或配置特定的 ClassFileLocator.Simple(byte[] A) 来实现），否则前面的工作都会白费。

场景演示：多 Agent 串联时的表现
假设 Agent A 已经修改了内存中的类（增加了一个方法），现在 Agent B 进场进行 retransform：
Agent B 使用 HYBRID：
发现类已加载 -> 读取内存中的 Class 对象 -> 看到了 Agent A 增加的方法 -> 能够基于此继续增强。
(这是正确的协作方式)
Agent B 使用 POOL_FIRST 或 POOL_ONLY：
优先/强制去读磁盘上的 .class 文件 -> 磁盘文件里没有 Agent A 加载的方法 -> Agent A 的修改被忽略。
(这会导致 Agent A 的修改丢失，甚至引发类结构冲突)
```
