# 怪物模型与贴图

先按[入门教程](../../docs/START-HERE.md)安装依赖并在命令提示符中激活环境。下面的命令使用演示目录里的文件，先用实际生成的目录名替换 demo-ABC。

```sh
python tools/monsters/prepare.py build/demo-ABC/sample.dae build/sample-mapped --map build/demo-ABC/map.json --chart body
python tools/monsters/atlas.py build/demo-ABC/armor.png build/demo-ABC/metal.png build/demo-ABC/input.png build/sample-atlas.png --width 512 --height 512
```

[开发流程](../../docs/WORKFLOW.md)说明了 DAE 导出要求、目标骨架映射、材质和游戏格式的交接。示例是人工生成的测试三角形。

## 怪物资源包检查工具

monster_package.py 用来检查一个你已经拥有并有权使用的怪物资源包。它只读取
monster.json 和包内文件，输出 SHA-256 清单。它不会提取原版游戏、生成模型、
修改 ARC，也不会把离线检查当成实机验收。

运行：

    python tools/monsters/monster_package.py path\to\package -o report.json

ready_for_review 只表示元数据包含模型、贴图、材质和骨架字段，不表示授权已核实，
也不表示游戏加载、动画、部位破坏或画质验收已经通过。

本工具不包含游戏文件、模型、贴图、ARC、存档或第三方依赖。

[炎王龙 Y 版本地构建说明](teostra_y/README.md)涵盖输入素材、构建命令和实机复核要点。
