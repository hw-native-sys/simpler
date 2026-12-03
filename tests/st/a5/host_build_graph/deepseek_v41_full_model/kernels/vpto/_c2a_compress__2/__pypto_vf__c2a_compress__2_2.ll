; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.pset.b16(i32)

declare { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6), i32, i32, i32)

declare { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6), i32, i32, i32)

declare <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat>, <256 x i1>, i32)

declare <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float>, <64 x float>, <256 x i1>)

declare <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float>, <256 x i1>, i32, i32, i32)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

define void @__pypto_vf__c2a_compress__2_2(ptr addrspace(6) %0) #0 {
  %2 = getelementptr float, ptr addrspace(6) %0, i64 3840
  %3 = getelementptr float, ptr addrspace(6) %0, i64 3328
  %4 = getelementptr bfloat, ptr addrspace(6) %0, i64 7808
  %5 = getelementptr bfloat, ptr addrspace(6) %0, i64 8320
  br label %6

6:                                                ; preds = %aivscope.latch, %1
  %7 = phi i64 [ %39, %aivscope.latch ], [ 0, %1 ]
  %8 = icmp slt i64 %7, 1
  br i1 %8, label %9, label %40

9:                                                ; preds = %6
  %10 = getelementptr float, ptr addrspace(6) %3, i64 0
  %11 = getelementptr bfloat, ptr addrspace(6) %0, i64 0
  %12 = getelementptr bfloat, ptr addrspace(6) %4, i64 0
  %13 = getelementptr bfloat, ptr addrspace(6) %5, i64 0
  %14 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %15 = call <64 x float> @llvm.hivm.vldsx1.v64f32(ptr addrspace(6) %2, i32 0, i32 0, i32 0)
  %16 = call <256 x i1> @llvm.hivm.pset.b16(i32 0)
  br label %17

17:                                               ; preds = %24, %9
  %18 = phi i16 [ %37, %24 ], [ 0, %9 ]
  %19 = phi ptr addrspace(6) [ %27, %24 ], [ %10, %9 ]
  %20 = phi ptr addrspace(6) [ %30, %24 ], [ %11, %9 ]
  %21 = phi ptr addrspace(6) [ %35, %24 ], [ %12, %9 ]
  %22 = phi ptr addrspace(6) [ %36, %24 ], [ %13, %9 ]
  %23 = icmp slt i16 %18, 8
  br i1 %23, label %24, label %38

24:                                               ; preds = %17
  %25 = call { <64 x float>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v64f32(ptr addrspace(6) %19, i32 256, i32 0, i32 1)
  %26 = extractvalue { <64 x float>, ptr addrspace(6) } %25, 0
  %27 = extractvalue { <64 x float>, ptr addrspace(6) } %25, 1
  %28 = call { <128 x bfloat>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128bf16(ptr addrspace(6) %20, i32 128, i32 14, i32 1)
  %29 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %28, 0
  %30 = extractvalue { <128 x bfloat>, ptr addrspace(6) } %28, 1
  %31 = call <64 x float> @llvm.hivm.vcvtff.bf162f32.x(<128 x bfloat> %29, <256 x i1> %16, i32 0)
  %32 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %26, <64 x float> %15, <256 x i1> %14)
  %33 = call <64 x float> @llvm.hivm.vmul.s.x.v64f32(<64 x float> %32, <64 x float> %31, <256 x i1> %14)
  %34 = call <128 x bfloat> @llvm.hivm.vcvtff.f322bf16.x(<64 x float> %33, <256 x i1> %14, i32 0, i32 0, i32 0)
  %35 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %34, ptr addrspace(6) %21, i32 128, i32 7, i32 1, <256 x i1> %14)
  %36 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v128bf16(<128 x bfloat> %34, ptr addrspace(6) %22, i32 128, i32 7, i32 1, <256 x i1> %14)
  %37 = add i16 %18, 1
  br label %17

38:                                               ; preds = %17
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %38
  %39 = add i64 %7, 1
  br label %6, !llvm.loop !1

40:                                               ; preds = %6
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
