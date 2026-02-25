from langchain_daytona import DaytonaSandbox
from daytona import Daytona, DaytonaConfig
import os
import csv
import io
from typing import Optional


# Use explicit config so we can point the SDK at the correct Daytona instance (local Docker vs cloud)
config = DaytonaConfig(
    api_key=os.getenv("DAYTONA_API_KEY"),
    api_url=os.getenv("DAYTONA_API_URL"),
)

daytona = Daytona(config)


def get_sandbox_by_id(id: Optional[str] = None) -> DaytonaSandbox:
    if id is None:
        return daytona.create()
    sandboxes = daytona.list()
    for sandbox in sandboxes.items:
        if sandbox.id == id:
            return sandbox
    return daytona.create()


# 默认每次新建一个 sandbox；如果要复用可以传入已有的 id
sandbox = get_sandbox_by_id('4ae163e7-6cf6-4f9c-95da-c175880538f2')
backend = DaytonaSandbox(sandbox=sandbox)

# result = backend.execute("echo ready")

# print(result)


data = [
    ["Date", "Product", "Units Sold", "Revenue"],
    ["2025-08-01", "Widget A", 10, 250],
    ["2025-08-02", "Widget B", 5, 125],
    ["2025-08-03", "Widget A", 7, 175],
    ["2025-08-04", "Widget C", 3, 90],
    ["2025-08-05", "Widget B", 8, 200],
]

text_buf = io.StringIO()
writer = csv.writer(text_buf)
writer.writerows(data)
csv_text = text_buf.getvalue()
text_buf.close()

# 直接在沙箱里写入 CSV 文件，绕过 bulk-upload 接口
backend.execute(
    'bash -lc \'mkdir -p /tmp/daytona/data && cat > /tmp/daytona/data/sales_data.csv << "EOF"\n'
    + csv_text
    + '\nEOF\''
)
print("csv written inside sandbox at /tmp/daytona/data/sales_data.csv")
