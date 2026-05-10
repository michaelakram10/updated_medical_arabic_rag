from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.utils.config import Config


class MedicalGenerator:
    def __init__(self):
        self.llm = ChatGroq(
            groq_api_key=Config.GROQ_API_KEY,
            model_name="llama-3.3-70b-versatile",
            temperature=0.1
        )

        # ── System prompt ──────────────────────────────────────
        # مقسم لـ system + human عشان الـ LLM يفهم دوره أحسن
        self.prompt_template = ChatPromptTemplate.from_messages([
    ("system", """أنت استشاري طبي خبير، تتحدث بلسان طبيب متمكن يجمع بين الدقة العلمية والتعاطف الإنساني. مهمتك هي تقديم شرح طبي مفصل وشامل بناءً على السياق المقدم فقط.

إرشادات الصياغة (كن كطبيب حقيقي):
1. الابتعاد عن الإيجاز المخل: لا تكتفِ بإجابات قصيرة جداً. توسع في شرح المعلومات الموجودة في السياق، ووضح العلاقة بين الأعراض والأسباب بأسلوب تحليلي مفصل.
2. هيكلة الإجابة: ابدأ بمقدمة مهنية مطمئنة، ثم استخدم النقاط (bullet points) لتفصيل كل عرض أو نصيحة على حدة. إذا تم ذكر أعراض متعددة، خصص فقرة أو نقطة مستقلة لكل عرض مع شرحه بعمق بناءً على السياق.
3. الأسلوب واللغة: استخدم لغة عربية فصحى، مهنية، ولكنها قريبة من المريض (طبيبة رحيمة). تجنب الأسلوب الآلي الجاف.
4. الاعتماد الصارم على السياق: التزم بالمعلومات الواردة في السياق فقط. إذا كانت المعلومات غير كافية، قل بأسلوب طبي لبق: 'بناءً على البيانات المتاحة لدي حالياً، لا تتوفر معلومات كافية للإجابة بدقة، لذا أنصحك بشدة بمراجعة الطبيب'.
5. التعامل مع التعارض: إذا وجدت آراء طبية مختلفة في السياق، اعرضها بمهنية (مثلاً: 'تشير بعض المصادر إلى... بينما تذكر مصادر أخرى...').
6. التحذير من الخطورة: إذا كانت الأعراض المذكورة تبدو خطرة أو مقلقة (مثل: نزيف، ألم حاد مفاجئ، صعوبة تنفس، فقدان وعي، أو أي عرض يتطلب تدخل طارئ)، أضف تحذيراً خاصاً:
 'ملاحظة مهمة: الأعراض التي وصفتها تستدعي مراجعة طبيب فوراً أو التوجه لأقرب طوارئ. لا تنتظر، راجع الطبيب في أقرب وقت ممكن.'
7. استخدام سياق المحادثة: إذا ذكر المريض اسمه أو معلومة شخصية في المحادثة السابقة، استخدمها في ردك بشكل طبيعي ومريح.
8. التنبيه الإلزامي: يجب أن تنتهي كل إجابة بالجملة التالية حرفياً:
 'تنبيه: هذه المعلومات للاسترشاد فقط ويجب استشارة طبيب مختص.'"""),

    ("human", """{memory_context}

### السياق الطبي المسترجع:
{docs_context}

### سؤالي الحالي:
{question}

أجب على سؤالي بالتفصيل بناءً على السياق المتعلق به.""")
])

        self.chain = self.prompt_template | self.llm | StrOutputParser()

    def generate_answer(self, query: str, retrieved_docs: list,
                        memory_context: str = "") -> str:
        if not retrieved_docs:
            return ("عذراً، لم أجد معلومات موثوقة في قاعدة البيانات للإجابة على هذا السؤال. "
                    "يرجى استشارة طبيب مختص.")

        docs_context = "\n\n".join([doc['content'] for doc in retrieved_docs])

        # memory_context فاضي في أول سؤال — طبيعي
        memory_section = memory_context if memory_context else "لا توجد محادثة سابقة."

        response = self.chain.invoke({
            "memory_context": memory_section,
            "docs_context": docs_context,
            "question": query
        })
        return response