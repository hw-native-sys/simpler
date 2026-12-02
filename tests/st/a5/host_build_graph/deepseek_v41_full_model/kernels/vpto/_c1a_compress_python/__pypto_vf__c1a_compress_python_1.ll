; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float>, <64 x float>)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float>, <64 x float>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vst.vld()

define void @__pypto_vf__c1a_compress_python_1(ptr addrspace(6) %0, i64 %1) #0 {
  %3 = getelementptr bfloat, ptr addrspace(6) %0, i64 6576
  %4 = getelementptr float, ptr addrspace(6) %0, i64 512
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %46, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %47

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 7)
  %10 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  %11 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  br label %12

12:                                               ; preds = %15, %8
  %13 = phi i64 [ %44, %15 ], [ 0, %8 ]
  %14 = icmp slt i64 %13, %1
  br i1 %14, label %15, label %45

15:                                               ; preds = %12
  %16 = mul i64 %13, 512
  %17 = add i64 %16, 448
  %18 = mul i64 %17, 2
  %19 = getelementptr i8, ptr addrspace(6) %3, i64 %18
  %20 = call <128 x bfloat> @llvm.hivm.vldsx1.v128bf16(ptr addrspace(6) %19, i32 0, i32 14, i32 0)
  %21 = mul i64 %13, 64
  %22 = mul i64 %21, 4
  %23 = getelementptr i8, ptr addrspace(6) %0, i64 %22
  %24 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %23, i32 0, i32 0, i32 0)
  %25 = mul i64 %21, 4
  %26 = getelementptr i8, ptr addrspace(6) %4, i64 %25
  %27 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %26, i32 0, i32 0, i32 0)
  %28 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %20, <256 x i1> %10, i32 0)
  %29 = call { <64 x float>, <64 x float> } @llvm.hivm.vdintlv.v64f32(<64 x float> %28, <64 x float> %28)
  %30 = extractvalue { <64 x float>, <64 x float> } %29, 0
  %31 = extractvalue { <64 x float>, <64 x float> } %29, 1
  %32 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %30, <64 x float> %24, <256 x i1> %9)
  %33 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %30, <64 x float> %27, <256 x i1> %9)
  %34 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %31, <64 x float> %27, <256 x i1> %9)
  %35 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %31, <64 x float> %24, <256 x i1> %9)
  %36 = call <64 x float> @llvm.hivm.vsub.s.x.v64f32(<64 x float> %32, <64 x float> %34, <256 x i1> %9)
  %37 = call <64 x float> @llvm.hivm.vadd.s.x.v64f32(<64 x float> %33, <64 x float> %35, <256 x i1> %9)
  %38 = call { <64 x float>, <64 x float> } @llvm.hivm.vintlv.v64f32(<64 x float> %36, <64 x float> %37)
  %39 = extractvalue { <64 x float>, <64 x float> } %38, 0
  %40 = extractvalue { <64 x float>, <64 x float> } %38, 1
  %41 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %39, <256 x i1> %11, i32 0, i32 0, i32 0)
  %42 = mul i64 %17, 2
  %43 = getelementptr i8, ptr addrspace(6) %3, i64 %42
  call void @llvm.hivm.vstsx1.v128bf16(<128 x bfloat> %41, ptr addrspace(6) %43, i32 0, i32 7, i32 0, <256 x i1> %11)
  %44 = add i64 %13, 1
  br label %12

45:                                               ; preds = %12
  call void @llvm.hivm.mem.bar.vst.vld()
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %45
  %46 = add i64 %6, 1
  br label %5, !llvm.loop !1

47:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
